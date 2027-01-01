use super::*;

impl SessionBuilder {
    pub(super) fn resolve_providers(&mut self) -> Result<ExecutionProviderOrder> {
        // EP selection is graph-independent (it only inspects the requested
        // device / explicit override), so resolve it *before* loading. The
        // loader then keeps a function-call node as an op — instead of inlining
        // it into its body — whenever this EP's claim gate reports a fused kernel
        // for it (the general "keep-as-op iff a kernel claims it, else inline"
        // policy). With no fused kernel the predicate declines and inlining is
        // byte-identical to the default path.

        let mut span = trace_span("session.select_execution_provider", "session");
        let providers = match std::mem::take(&mut self.execution_policy) {
            ExecutionPolicy::Explicit(providers) => providers,
            ExecutionPolicy::Auto(device) => {
                ExecutionProviderOrder::new(select_execution_provider(&device)?)
            }
        };
        let ep = &providers.primary;
        if let Some(span) = span.as_mut() {
            span.set_args(
                Args::new()
                    .with("provider", ep.name().to_string())
                    .with("device", ep.device_type().trace_name().into_owned())
                    .with("device_index", ep.device_id().index as u64),
            );
        }
        Ok(providers)
    }

    pub(super) fn load_model_source(
        &mut self,
        provider: &Provider,
    ) -> Result<PreparedSessionModel> {
        let keep_as_op = |node: &nxrt_ir::Node,
                          opset: u64,
                          dtypes: &[nxrt_ir::DataType],
                          function: &nxrt_ir::onnx::FunctionProto,
                          has_local_calls: bool| {
            // Keep ingress calls until graph-level lowering can inspect the actual
            // operands. Unresolved calls still have their model-local fallback
            // in the IR function catalog for provider legalization.
            nxrt_optimizer::MicrosoftDomainLowering::is_ingress_candidate(node, Some(opset))
                || provider.retains_model_function(node, opset, dtypes, function, has_local_calls)
        };
        let (graph, weights, model_dir, model_path, metadata) = match self.model_source.take() {
            Some(ModelSource::Bound(mut model)) => {
                if !self.keyed_weight_files.is_empty() {
                    return Err(nxrt_loader::LoaderError::GraphBuild(
                            "model_graph(graph, store) already supplies bound weight owners and cannot also use keyed_weight_file; use model_graph_with_keyed_weights(graph, files) to bind unresolved initializers, or supply only the original bound store".into(),
                        ).into());
                }
                model.graph.refresh_model_function_specializations();
                return Ok(model);
            }
            Some(ModelSource::Keyed { graph, mut files }) => {
                files.append(&mut self.keyed_weight_files);
                let (graph, weights) = nxrt_loader::bind_graph_keyed_weights(
                    graph,
                    &files,
                    self.external_mapping_admission.clone(),
                    &self.load_limits,
                )?;
                (
                    graph,
                    weights,
                    PathBuf::from("."),
                    None,
                    ModelMetadata::default(),
                )
            }
            Some(ModelSource::Path(path)) => {
                let path = std::path::absolute(&path)
                    .map_err(|source| nxrt_loader::LoaderError::Io { path, source })?;
                // The EPContext load path resolves `embed_mode=0` external blob
                // paths relative to the model file's directory, so
                // retain it (same base dir the loader used for external data).
                let model_dir = path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."));
                let bytes = nxrt_loader::read_model_binary(&path, &self.load_limits)?;
                let metadata = {
                    let mut span = trace_span("load.model_metadata", "load");
                    let metadata = model_metadata_from_bytes(&bytes, &self.load_limits)?;
                    if let Some(span) = span.as_mut() {
                        span.set_args(
                            Args::new()
                                .bytes(bytes.len() as u64)
                                .with("metadata_props", metadata.metadata_props.len() as u64),
                        );
                    }
                    metadata
                };
                let (g, w) = if let Some(shared) = &self.shared_external_mappings {
                    nxrt_loader::load_model_bytes_with_keyed_weights_filtered_and_shared_mappings(
                        &bytes,
                        &model_dir,
                        &self.keyed_weight_files,
                        &keep_as_op,
                        self.external_mapping_admission.clone(),
                        shared,
                        &self.load_limits,
                    )?
                } else {
                    nxrt_loader::load_model_bytes_with_keyed_weights_filtered(
                        &bytes,
                        &model_dir,
                        &self.keyed_weight_files,
                        &keep_as_op,
                        self.external_mapping_admission.clone(),
                        &self.load_limits,
                    )?
                };
                (g, w, model_dir, Some(path), metadata)
            }
            Some(ModelSource::Bytes(bytes)) => {
                let metadata = {
                    let mut span = trace_span("load.model_metadata", "load");
                    let metadata = model_metadata_from_bytes(&bytes, &self.load_limits)?;
                    if let Some(span) = span.as_mut() {
                        span.set_args(
                            Args::new()
                                .bytes(bytes.len() as u64)
                                .with("metadata_props", metadata.metadata_props.len() as u64),
                        );
                    }
                    metadata
                };
                let (g, w) = nxrt_loader::load_model_bytes_with_keyed_weights_filtered(
                    &bytes,
                    ".",
                    &self.keyed_weight_files,
                    &keep_as_op,
                    self.external_mapping_admission.clone(),
                    &self.load_limits,
                )?;
                (g, w, PathBuf::from("."), None, metadata)
            }
            None => return Err(SessionError::NoModelSource),
        };
        Ok(PreparedSessionModel {
            graph,
            weights,
            model_dir,
            model_path,
            metadata,
        })
    }

    // Both disk cache hits and explicitly supplied artifacts must retain
    // the caller's execution policy, funding and sibling resource ownership.
    pub(super) fn context_builder(&self, providers: ExecutionProviderOrder) -> Self {
        let mut builder = Self::new()
            .execution_providers(providers)
            .load_limits(self.load_limits)
            .runtime_policy(self.runtime_policy)
            .warmup(self.warmup_shapes.clone());
        for (port, axis, extent) in &self.dimension_overrides {
            builder = builder.dimension_override(port.clone(), *axis, *extent);
        }
        if let Some(storage) = self.sibling_storage.clone() {
            builder = builder.sibling_executor_storage(storage);
        }
        if let Some(cpu) = self.cpu_fallback_provider.clone() {
            builder = builder.cpu_fallback_provider(cpu);
        }
        if let Some(group) = &self.weight_sharing_group {
            builder = builder.weight_sharing_group(group);
        }
        if let Some(profile_name) = &self.weight_sharing_profile_name {
            builder = builder.weight_sharing_profile_name(profile_name.clone());
        }
        builder.execution_resources = self.execution_resources.clone();
        builder.external_mapping_admission = self.external_mapping_admission.clone();
        builder
    }

    pub(super) fn prepare_signature(
        &self,
        graph: &mut nxrt_ir::Graph,
        source: Option<&nxrt_ir::Graph>,
    ) -> Result<()> {
        // A provider rewrite or dead-code elimination must never silently drop
        // an experimental state requirement before its admission checks.
        state::require_portable(graph)?;
        executor::prepare_execution(graph)?;
        apply_dimension_overrides(graph, &self.dimension_overrides)?;
        if let Some(source) = source {
            epcontext_cache::restore_boundary(source, graph)?;
        } else {
            shape_specialization::declare_varying_extents(graph, &self.varying_boundary_extents)?;
        }
        Ok(())
    }
}
