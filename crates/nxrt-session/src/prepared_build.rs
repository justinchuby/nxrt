use super::*;

impl SessionBuilder {
    pub(super) fn build_prepared(
        mut self,
        sources: Option<&[nxrt_ir::parameter_overlay::ParameterSource]>,
        context: ContextBuild<'_>,
    ) -> Result<(
        InferenceSession,
        Vec<nxrt_ir::parameter_overlay::ParameterInputLayout>,
    )> {
        let ep_context_config = Self::parse_options(&self.options)?;
        if self.resolve_context.is_some() && !matches!(context, ContextBuild::Source) {
            return Err(nxrt_loader::LoaderError::EpContext(
                "two context sources configured, choose either a resolver or an explicit wrapper"
                    .into(),
            )
            .into());
        }
        if self.compiled_host_placement.is_some() {
            let unsupported = [
                (
                    !matches!(self.execution_policy, ExecutionPolicy::Explicit(_)),
                    "configure an explicit order of Host compilers",
                ),
                (
                    ep_context_config.enable || self.ep_context_cache_dir.is_some(),
                    "disable EPContext export and caching",
                ),
                (
                    self.runtime_policy.require_cuda,
                    "disable require_cuda for a Host-only cover",
                ),
                (
                    self.runtime_policy.log_growing_symbols,
                    "disable growing-symbol diagnostics for compiled Host covers",
                ),
                (
                    self.cpu_fallback_provider.is_some(),
                    "include any CPU compiler in the explicit provider order instead of configuring a separate fallback",
                ),
                (
                    self.sibling_storage.is_some(),
                    "omit sibling storage for a compiled Host cover",
                ),
                (
                    !self.varying_boundary_extents.is_empty(),
                    "use fixed Host boundary extents",
                ),
                (
                    sources.is_some_and(|sources| !sources.is_empty()),
                    "omit parameter overlays for a compiled Host cover",
                ),
            ];
            if let Some((_, reason)) = unsupported.into_iter().find(|&(blocked, _)| blocked) {
                return Err(SessionError::HeterogeneousExecutionUnsupported {
                    placement_summary: format!("compiled Host placement: {reason}"),
                });
            }
        }

        let allows_host_root = !ep_context_config.enable
            && !self.runtime_policy.require_cuda
            && !self.runtime_policy.log_growing_symbols
            && sources.is_none_or(|sources| sources.is_empty());
        let preparation = if ep_context_config.enable {
            PreparationOptions::Export
        } else if self.placement_cost_model.is_some()
            || self.compiled_host_placement.is_some()
            || self
                .placement_control
                .as_ref()
                .is_some_and(PlacementControl::fixes_source)
        {
            PreparationOptions::Fixed
        } else {
            PreparationOptions::Provider
        };
        let target_is_gpu = match &self.execution_policy {
            ExecutionPolicy::Auto(device) => device_preference_is_gpu(device),
            ExecutionPolicy::Explicit(order) => !order.primary.device_type().is_host_accessible(),
        };
        let providers = self.resolve_providers()?;
        let PreparedSessionModel {
            mut graph,
            weights,
            model_dir,
            model_path,
            metadata: model_metadata,
        } = self.load_model_source(&providers.primary)?;
        let restore = match context {
            ContextBuild::Restore(source) => Some(source),
            _ => None,
        };
        self.prepare_signature(&mut graph, restore)?;

        let parameter_inputs = if let Some(sources) = sources.filter(|sources| !sources.is_empty())
        {
            let names = nxrt_ir::parameter_overlay::resolve_parameter_sources(&graph, sources)?;
            let lowered =
                nxrt_ir::parameter_overlay::plan_parameter_overlays(graph, &names)?.lower()?;
            let (lowered, inputs) = lowered.into_parts();
            graph = lowered;
            inputs
        } else {
            Vec::new()
        };

        // Decoder precision rewrite (opt-in). Applied here — on the freshly
        // loaded graph, before the I/O signature (`IoMeta`) is computed and
        // before EP optimization — so the KV/logits buffers and the executor
        // graph agree on the rewritten dtype. A strict no-op for the default
        // `DecodePrecision::Model`, for non-GPU devices, and for any graph that
        // is not an fp32-activation quantized decoder, so the default path and
        // native fp16 models stay bit-identical.
        {
            let nodes_before = graph.num_nodes();
            let mut span = trace_span("session.fp16_decode", "session");
            fp16_decode::maybe_convert_decode_fp16(
                &mut graph,
                &weights,
                self.decode_precision,
                target_is_gpu,
            );
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("nodes_before", nodes_before as u64)
                        .with("nodes_after", graph.num_nodes() as u64)
                        .with("device_gpu", target_is_gpu),
                );
            }
        }

        // Select only after the effective tensor signature is known. The
        // inner wrapper builder never inherits the resolver. A miss leaves
        // the original placement and disk-cache choices intact.
        let allow_embedded = parameter_inputs.is_empty()
            && self.compiled_host_placement.is_none()
            && !ep_context_config.enable
            && self.ep_context_cache_dir.is_none();
        let admitted = self.resolve_stage_context(
            &graph,
            &weights,
            &providers.primary,
            context,
            allow_embedded,
        )?;
        let capture = if admitted.is_none()
            && let Some(sink) = self.capture_context.take()
        {
            Some(epcontext::StageCapture::new(
                sink,
                compute_stage_fingerprint(&graph, &weights)?,
            ))
        } else {
            None
        };
        // A persistent root retains its allocation owner. Sibling headers
        // are funded separately when a sibling is requested.
        let can_plan_controlled_regions = allows_host_root
            && self.sibling_storage.is_none()
            && capture.is_none()
            && self.cpu_fallback_provider.is_none()
            && self.varying_boundary_extents.is_empty()
            && self.ep_context_cache_dir.is_none()
            && admitted.is_none();

        // Required interchange lowering precedes source-coordinate placement.
        lower_ingress(&mut graph, &weights, !ep_context_config.enable)?;

        let mut providers = providers;
        let shared_weight_guard: Option<std::sync::Arc<SharedWeightSessionGuard>> =
            if let Some(group) = &self.weight_sharing_group {
                // Explicit Host cover discovery filters out excluded and
                // incompatible providers before attaching its actual issuers.
                if self.compiled_host_placement.is_none() {
                    for provider in std::iter::once(&providers.primary).chain(&providers.additional)
                    {
                        provider.attach_shared_weight_group(group)?;
                    }
                }
                let label = self
                    .weight_sharing_profile_name
                    .clone()
                    .or_else(|| {
                        model_path
                            .as_deref()
                            .and_then(Path::file_stem)
                            .and_then(|s| s.to_str())
                            .map(str::to_owned)
                    })
                    .unwrap_or_else(|| "session".to_owned());
                let guard = std::sync::Arc::new(group.attach_session(label));
                let mut deduplicated_inline: Vec<(
                    nxrt_ir::ValueId,
                    std::sync::Arc<nxrt_ir::TensorData>,
                )> = Vec::new();
                for (&vid, wref) in graph.initializers() {
                    if let Some(digest) = weights.content_digest(wref) {
                        let wid = WeightId::from_digest(digest);
                        let byte_len = weights.bytes(wref).map_or(0, |b| b.len());
                        let host_backing: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> =
                            match wref {
                                nxrt_ir::WeightRef::Inline(tensor) => {
                                    Some(std::sync::Arc::clone(tensor)
                                        as std::sync::Arc<dyn std::any::Any + Send + Sync>)
                                }
                                _ => weights.retained_bytes(wref).map(|tb| {
                                    std::sync::Arc::new(tb)
                                        as std::sync::Arc<dyn std::any::Any + Send + Sync>
                                }),
                            };
                        let reg = guard.register_weight(
                            wid,
                            wref.dtype(),
                            wref.dims().to_vec(),
                            byte_len,
                            host_backing,
                        );
                        // Rebind duplicate inline initializers to the group's
                        // canonical `Arc<TensorData>` so sibling sessions truly
                        // share one physical host allocation.
                        if reg.was_deduplicated
                            && matches!(wref, nxrt_ir::WeightRef::Inline(_))
                            && let Some(canonical_any) = reg.canonical_backing
                            && let Ok(canonical_tensor) =
                                canonical_any.downcast::<nxrt_ir::TensorData>()
                            && canonical_tensor.dtype == wref.dtype()
                            && canonical_tensor.dims == wref.dims()
                        {
                            deduplicated_inline.push((vid, canonical_tensor));
                        }
                    }
                }
                for (vid, canonical_tensor) in deduplicated_inline {
                    graph.set_initializer(vid, nxrt_ir::WeightRef::Inline(canonical_tensor));
                }
                Some(guard)
            } else {
                None
            };

        if let Some(admit_resources) = self.compiled_host_placement.take() {
            let mut session = self.build_compiled_host_cover(
                graph,
                weights,
                model_path.as_deref(),
                providers,
                admit_resources,
                shared_weight_guard,
            )?;
            session.model_metadata = model_metadata;
            session.ep_context_config = ep_context_config;
            warmup_configured_session(&mut session, &self.warmup_shapes)?;
            return Ok((session, parameter_inputs));
        }

        // Do not store transient residency pins on the public plan. Keep
        // them through provider preparation, including every early error.
        let (placement_plan, _placement_pins) = if let Some(control) = self.placement_control.take()
        {
            let candidates = placement_candidates(&providers);
            let mut planner = PlacementPlanner::new(candidates).with_control(control);
            if let Some(guard) = &shared_weight_guard {
                planner = planner.with_shared_weight_group(guard.group());
            }
            if let Some(cost_model) = self.placement_cost_model.take() {
                planner = planner.with_cost_model(cost_model);
            }
            let region_planning = placement::SessionRegionPlanning {
                resources: self.execution_resources.as_ref(),
                model_path: model_path.as_deref(),
                preparation,
            };
            let (plan, pins) = planner.plan_for_build(
                &graph,
                Some(&weights),
                &self.load_limits,
                can_plan_controlled_regions.then_some(region_planning),
            )?;
            (Some(plan), pins)
        } else {
            (None, Default::default())
        };

        let mut cache_writer = None;
        let mut pending_manifest_profile: Option<(PathBuf, String, EpContextProfileEntry)> = None;

        let plan_allows_primary_plugin_cache = placement_plan.as_ref().is_none_or(|plan| {
            plan.report
                .heterogeneous
                .node_placement
                .values()
                .all(|&ep| ep == nxrt_ep_api::EpId(0))
        });

        if let Some((compiled, owner)) = admitted {
            if !plan_allows_primary_plugin_cache || epcontext_cache::has_context(&graph) {
                return Err(nxrt_loader::LoaderError::EpContext(
                    "embedded restore requires an ordinary source on the primary provider, supply the original tensor graph and compatible placement".into()
                ).into());
            }
            let primary = providers
                .primary
                .as_any()
                .and_then(|any| any.downcast_ref::<PluginExecutionProvider>());
            if let Some(plugin) = primary {
                providers.primary = std::sync::Arc::new(plugin.without_ep_context_dump()?);
            }
            let (mut restored, _) = self
                .context_builder(providers)
                .model_graph(compiled, owner)
                .build_prepared(None, ContextBuild::Restore(&graph))?;
            restored.model_metadata = model_metadata;
            restored.placement_plan = placement_plan.map(|prepared| prepared.report);
            return Ok((restored, parameter_inputs));
        }

        if let Some(capture) = &capture {
            let Some(plugin) = providers
                .primary
                .as_any()
                .and_then(|any| any.downcast_ref::<PluginExecutionProvider>())
                .filter(|plugin| {
                    plan_allows_primary_plugin_cache
                        && !epcontext_cache::has_context(&graph)
                        && plugin.spec().contract().resident_binding().is_some()
                        && !plugin.has_ep_context_configuration()
                })
            else {
                return Err(nxrt_loader::LoaderError::EpContext(
                    "capture requires an ordinary source on one primary Device plugin with file export disabled".into()
                ).into());
            };
            providers.primary = std::sync::Arc::new(plugin.with_ep_context_capture(&capture.slot));
        }

        if let Some(cache_dir) = self.ep_context_cache_dir.as_deref()
            && plan_allows_primary_plugin_cache
            && parameter_inputs.is_empty()
            && !epcontext_cache::has_context(&graph)
            && let Some(plugin) = providers
                .primary
                .as_any()
                .and_then(|any| any.downcast_ref::<PluginExecutionProvider>())
            && plugin.spec().options().get("ep.context_enable") != Some("1")
            && let Ok(library) = plugin.library()
        {
            let cache = epcontext_cache::EpContextDiskCache::new(cache_dir);
            let key = compute_model_fingerprint(&graph, &weights, plugin.spec())?;
            let entry = cache.entry(&key);
            let make_manifest_profile =
                |target_path: &Path| -> Result<Option<(PathBuf, String, EpContextProfileEntry)>> {
                    let Some(group) = &self.weight_sharing_group else {
                        return Ok(None);
                    };
                    let profile_name = self
                        .weight_sharing_profile_name
                        .clone()
                        .unwrap_or_else(|| key.as_str()[..16].to_owned());
                    let weight_ids = epcontext_cache::collect_graph_weight_ids(&graph, &weights)?
                        .into_iter()
                        .map(|id| id.to_hex())
                        .collect();
                    let now_secs = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs());
                    Ok(Some((
                        cache_dir.to_path_buf(),
                        group.group_id().to_owned(),
                        EpContextProfileEntry {
                            profile_name,
                            cache_key: key.clone(),
                            ctx_onnx_path: target_path.to_path_buf(),
                            compat_path: epcontext_cache::compat_sidecar_path(target_path),
                            plugin_provider: plugin.spec().provider_name().to_owned(),
                            weight_ids,
                            added_at_unix_secs: now_secs,
                        },
                    )))
                };
            let reader = entry.try_read();
            if reader.is_some()
                && let epcontext_cache::EpContextCacheLookup::Hit(ctx_path) = cache.lookup(
                    &key,
                    Some(library),
                    plugin.spec().registration(),
                    plugin.spec().device_type(),
                )
                && let Ok(reload_ep) = plugin.without_ep_context_dump()
            {
                let mut reload_providers = providers.clone();
                reload_providers.primary = std::sync::Arc::new(reload_ep);
                let reload_builder = self.context_builder(reload_providers).model(&ctx_path);
                if let Ok((mut cached_session, _)) =
                    reload_builder.build_prepared(None, ContextBuild::Restore(&graph))
                {
                    // The wrapper describes the compiled graph, not the caller's model.
                    cached_session.model_metadata = model_metadata;
                    cached_session.placement_plan = placement_plan.map(|prepared| prepared.report);
                    if let Some((dir, group_id, profile_entry)) = make_manifest_profile(&ctx_path)?
                    {
                        let manifest_cache = epcontext_cache::EpContextDiskCache::new(dir);
                        manifest_cache.register_group_profile(&group_id, profile_entry, None)?;
                    }
                    return Ok((cached_session, parameter_inputs));
                }
            }
            // Release the read lease before attempting replacement. Another
            // user of the entry can finish undisturbed while we compile locally.
            if let Some(writer) = reader.and_then(|guard| guard.try_replace()) {
                cache_writer = Some(writer);
                pending_manifest_profile = make_manifest_profile(&entry.ctx_onnx_path)?;
                let dump_ep = plugin
                    .with_ep_context_cache_target(&entry.ctx_onnx_path)
                    .map_err(SessionError::Ep)?;
                providers.primary = std::sync::Arc::new(dump_ep);
            }
        }

        let original_weights = std::sync::Arc::clone(&weights);
        let mut session = InferenceSession::from_parts_with_model_path(
            graph,
            weights,
            &model_dir,
            model_path,
            ep_context_config,
            model_metadata,
            SessionExecutionConfig {
                try_host_root: allows_host_root,
                preparation,
                load_limits: self.load_limits,
                runtime_policy: self.runtime_policy,
                sibling_storage: self.sibling_storage,
                providers,
                fallback_provider: self.cpu_fallback_provider,
                execution_resources: self.execution_resources,
                shared_weights: shared_weight_guard,
                placement_plan,
            },
        )?;
        if let Some((cache_dir, group_id, profile_entry)) = pending_manifest_profile
            && profile_entry.ctx_onnx_path.is_file()
        {
            let cache = epcontext_cache::EpContextDiskCache::new(cache_dir);
            cache.register_group_profile(&group_id, profile_entry, None)?;
        }
        drop(cache_writer);
        // Packed overlay capabilities are published only after the actual
        // provider has compiled the base without expanding its original matrix.
        for ports in &parameter_inputs {
            for (original, compiled) in ports.compiled_packed_sources(session.graph())? {
                original_weights
                    .validate_shared_backing(original, session.exec.weights(), compiled)
                    .map_err(|source| SessionError::ParameterBaseOwner {
                        parameter: ports.parameter().name().to_owned(),
                        source,
                    })?;
            }
        }
        warmup_configured_session(&mut session, &self.warmup_shapes)?;
        if let Some(capture) = capture {
            capture.finish(session.graph(), &self.load_limits)?;
        }
        Ok((session, parameter_inputs))
    }
}
