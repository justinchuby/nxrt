use super::*;

impl Engine {
    #[inline(never)]
    pub(super) fn from_native_model_directory(
        model_directory: ModelDirectory,
        config: EngineConfig,
        metadata_hints: MetadataHints,
        mut metadata: InferenceMetadata,
        native_device: crate::native_decode::NativeDecodeDevice,
        authority: NativeLoadAuthority<'_>,
        prepared: &Arc<PreparedModel>,
    ) -> anyhow::Result<Box<Self>> {
        if matches!(
            prepared.hosted_workflow(),
            Some(crate::pipeline::HostedWorkflowSource::Files(_))
        ) {
            anyhow::ensure!(
                native_device == crate::NativeDecodeDevice::Cpu,
                "original hosted workflow was prepared for Native CPU, but actual load selected {native_device:?}; retain CPU placement or prepare another supported source"
            );
        }
        let NativeLoadAuthority {
            explicit_cuda,
            operator_vram_limit,
            provider: authority_provider,
            domain: authority_domain,
            shared_cpu_derived_weights,
            shared_decoder_source,
        } = authority;
        anyhow::ensure!(
            !matches!(config.speculative_mode, SpeculativeMode::DraftModel)
                || config.draft_model.is_some(),
            "Native DraftModel requires draft_model to name an independent decoder package; configure its actual model directory before requesting Draft speculation"
        );
        anyhow::ensure!(
            config.draft_model.is_none()
                || !matches!(
                    config.speculative_mode,
                    SpeculativeMode::Mtp(_) | SpeculativeMode::Eagle3(_)
                ),
            "Native configuration selects both an independent draft_model and MTP; choose one actual proposer model for this Engine"
        );
        // Auto-derive the decoder `io` port contract from the ONNX graph when the
        // package's `inference_metadata.yaml` declares none. This engages ONLY
        // for hybrid linear-attention decoders — graphs that expose recurrent
        // `conv_state`/`recurrent_state` state pairs alongside sparse dense KV
        // (qwen3.5/3.6). Their thin sidecars declare only `grouped_query_attention`
        // and no `io` block, so the KV-geometry / Resource-Governor sizing below
        // (and the native decode step driver) have no port contract and the load
        // fails `per-layer KV page geometry is unknown`. The derivation is
        // attribute/shape-driven (via `derive_decoder_io_from_graph`), never
        // model-name-gated, and mirrors the native decode driver's own
        // `derive_fallback_io`: a declared `io` block always wins, and pure-dense
        // decoders (no recurrent state pairs) yield no derived spec and keep their
        // existing load path unchanged. See #384 and the qwen3.5-27B enablement.
        if !prepared.is_imported() {
            maybe_fill_hybrid_io_from_graph(
                &mut metadata,
                &model_directory.model_path,
                &config.onnx_load_limits,
            )?;
        }
        anyhow::ensure!(
            config.startup_lora.is_empty()
                || native_device == crate::native_decode::NativeDecodeDevice::Cpu,
            "--lora/--lora-scaled startup registration requires Native CPU, received device {native_device:?}; explicitly select --device cpu instead of an implicit device fallback"
        );
        let native_adapter_service = match prepared.hosted_workflow() {
            Some(product) => {
                // The full hosted interpreter owns every auxiliary semantic
                // extension. The core consumes only its selected graph ABI.
                let io = product.admit_hosted_decoder_io()?;
                metadata.set_derived_decoder_io(io);
                None
            }
            None => admit_native_adapter_discovery(&metadata, &native_device)?,
        };
        let scoped_startup = prepared.startup_adapter_product(config.startup_lora.len())?;
        let native_adapter_service = if config.startup_lora.is_empty() {
            native_adapter_service
        } else if let Some(product) = scoped_startup {
            Some(Arc::new(product.declaration().clone()))
        } else {
            // Unregistered files are intent, not authored/executable metadata.
            // Keep the package valid while its independent source catalogue is staged.
            Some(Arc::new(crate::pipeline::startup_lora_declaration(
                &metadata,
                config.startup_lora.len(),
            )?))
        };
        // Keep derived ports local to the admitted package. Mobius owns
        // proposal metadata and precedence over inferred graph signatures.
        if let Some(seeded) = nxrt_mobius::proposal::mtp::target_decoder_abi(&metadata) {
            metadata.set_derived_decoder_io(seeded);
        }
        let tokenizer = prepared
            .tokenizer()
            .context("load the shared prepared Native tokenizer")?;
        let fim_config = if prepared.is_imported() {
            crate::processors::fim_config_from_metadata(&metadata, &tokenizer)?
        } else {
            load_fim_config_from_model_dir(&model_directory.root, &metadata, &tokenizer)?
        };
        let kv_model = {
            let _span = nxrt_tracer::prof_span!("engine.native_kv_model_info");
            let decoder_abi = metadata.decoder_io();
            let kv_inputs = decoder_abi
                .and_then(|io| io.kv_inputs.clone())
                .unwrap_or_default();
            let kv_outputs = decoder_abi
                .and_then(|io| io.kv_outputs.clone())
                .unwrap_or_default();
            let graph_io = prepared
                .native_graph_io(&kv_inputs, &kv_outputs, &config.onnx_load_limits)
                .map_err(|e| {
                    anyhow::anyhow!("Failed to read native decoder graph I/O for KV geometry: {e}")
                })?;
            let packed = prepared
                .import()
                .map(|imported| imported.kv_storage().packed_format())
                .transpose()?
                .flatten();
            infer_kv_model_info(
                &graph_io,
                decoder_abi,
                config.page_size,
                config.kv_cache_dtype,
                packed,
            )
            .context("failed to infer native decoder KV geometry from model graph I/O")?
        };
        let decoder_abi = metadata.decoder_io();
        let governor_kv_config = match kv_model.as_ref() {
            Some(kv_model) => governor_native_kv_config(Some(kv_model), &config)?,
            None if decoder_abi_declares_only_fixed_state(decoder_abi) => {
                governor_no_paged_kv_config(&config)?
            }
            None => governor_kv_config(None, &config)?,
        };
        let graph_weights = match prepared.import() {
            Some(imported) => crate::keyed_weights::GraphWeightFiles::from_prepared(imported)?,
            None => {
                crate::keyed_weights::GraphWeightFiles::resolve(&model_directory.root, &metadata)?
            }
        };
        let graph_files = graph_weights.for_graph(&model_directory.model_path)?;
        let keyed_weight_files = graph_files.map_or(&[][..], |files| files.containers.as_slice());
        // CPU and explicitly scoped plugins admit original external decoder
        // backing before planning under their final Engine Host domain.
        let host_planning = if let Some(imported) = prepared.import() {
            Some(imported.planning.clone())
        } else if matches!(
            native_device,
            crate::native_decode::NativeDecodeDevice::Cpu
                | crate::native_decode::NativeDecodeDevice::HybridExperts { .. }
                | crate::native_decode::NativeDecodeDevice::Plugin {
                    plugin_host_resources: Some(_),
                    ..
                }
        ) {
            Some(
                super::super::governor::HostPlanningDomain::resolve(
                    &config.limits,
                    native_device.cuda_index(),
                    authority_provider,
                )
                .context("resolve Native Host domain before decoder weight planning")?,
            )
        } else {
            None
        };
        let fixed_mapping_admission = match prepared.import() {
            Some(imported) => Some(Arc::clone(&imported.mapping)),
            None => host_planning
                .as_ref()
                .map(|planning| planning.mapping_admission()),
        };
        let model_weight_bytes = match prepared.import() {
            // The original admitted file already includes every keyed region.
            // The ordinary ONNX estimator adds declared external lengths, so
            // adding that estimate would count GGUF payload storage twice.
            Some(imported) => match &imported.paired_workflow {
                Some(workflow) => workflow.source_bytes,
                None => imported.sources.iter().try_fold(0u64, |total, source| {
                    total
                        .checked_add(source.source().length())
                        .context("original GGUF source group length overflows")
                })?,
            },
            None => match prepared.hosted_workflow() {
                Some(product) => product.memory_profile(&config.onnx_load_limits)?.0,
                None => device_weight_package_bytes(
                    &model_directory.model_path,
                    &config.onnx_load_limits,
                )?,
            },
        };
        let cpu_planning = fixed_mapping_admission
            .as_ref()
            .map(|admission| {
                match prepared.import() {
                    Some(imported) => {
                        super::super::fixed_weights::CpuPlanningGraph::from_keyed_graph(
                            prepared.execution_graph(imported).clone(),
                            keyed_weight_files,
                            Arc::clone(admission),
                            &config.onnx_load_limits,
                        )
                    }
                    None => super::super::fixed_weights::CpuPlanningGraph::load(
                        &model_directory.model_path,
                        keyed_weight_files,
                        Arc::clone(admission),
                        &config.onnx_load_limits,
                    ),
                }
                .context("load Native CPU planning graph with pre-admitted external Host backing")
            })
            .transpose()?;
        let mut graph_memory = match &cpu_planning {
            Some(planning) => match planning.graph() {
                Ok(graph) => analyze_graph_memory(graph),
                Err(error) => GraphMemoryEvidence {
                    access_pattern: WeightAccessPattern::Unknown,
                    per_layer_weight_bytes: Vec::new(),
                    reason: format!("ONNX graph/keyed-weight analysis was unavailable: {error}"),
                },
            },
            None => analyze_model_memory_with_keyed_weights(
                &model_directory.model_path,
                keyed_weight_files,
                &config.onnx_load_limits,
            )?,
        };
        if let Some(product) = prepared.hosted_workflow() {
            graph_memory = product.memory_profile(&config.onnx_load_limits)?.1;
        }
        let minimum_useful_weight_budget_bytes = graph_memory
            .per_layer_weight_bytes
            .iter()
            .map(|layer| layer.bytes)
            .max()
            .unwrap_or(0);
        // The device (VRAM) capacity stays honestly `None` when it cannot be
        // measured (#947): it is reported verbatim as `resolved_device_budget`
        // and never borrows the host tier. The residency verdict is a separate,
        // still-knowable fact, sized against the physical hot tier the weights
        // will really occupy: the measured VRAM budget when the native load
        // targets a queryable CUDA device, else the measured host-RAM ceiling
        // the CPU-native weights actually live in. A model that plainly fits the
        // host RAM it will occupy must read `FullResident`, not `Unknown`, and no
        // device number is fabricated to make it so (an explicit `--vram-limit`
        // still resolves to `Some`; if host RAM itself is unmeasurable, the
        // residency ceiling stays `None`).
        let resolved_vram_bytes =
            resolve_vram_limit_bytes(&config.limits, native_device.cuda_index())?;
        anyhow::ensure!(
            explicit_cuda.is_none() || resolved_vram_bytes.is_some(),
            "cannot resolve the Device memory budget for explicit Native CUDA; verify the NVIDIA driver and selected ordinal or set an explicit VRAM byte limit"
        );
        let residency_ceiling_bytes =
            resolve_memory_strategy_hot_tier_bytes(&config.limits, native_device.cuda_index())?;
        #[cfg(feature = "native-cuda")]
        let required_device_non_weight_bytes = if explicit_cuda.is_none()
            && matches!(
                native_device,
                crate::native_decode::NativeDecodeDevice::Cuda { .. }
            ) {
            let metadata_max_len = metadata
                .model
                .as_ref()
                .and_then(|model| model.max_sequence_length);
            let max_context = crate::native_decode::configured_cuda_kv_max_len()?
                .map(|limit| metadata_max_len.map_or(limit, |metadata| limit.min(metadata)))
                .or(metadata_max_len);
            let kv_bytes = governor_kv_config
                .bytes_per_token()
                .zip(max_context)
                .map_or(0, |(bytes, max_context)| {
                    bytes.saturating_mul(max_context as u64)
                });
            let recurrent_bytes = if let Some(imported) = prepared.import() {
                crate::native_decode::recurrent_state_bytes_from_graph(
                    prepared.execution_graph(imported),
                    decoder_abi,
                )?
            } else {
                let graph =
                    nxrt_loader::load_model(&model_directory.model_path, &config.onnx_load_limits)
                        .context("loading native graph for recurrent-state memory planning")?;
                crate::native_decode::recurrent_state_bytes_from_graph(&graph, decoder_abi)?
            };
            kv_bytes.saturating_add(recurrent_bytes)
        } else {
            0
        };
        #[cfg(not(feature = "native-cuda"))]
        let required_device_non_weight_bytes = 0;
        #[cfg(feature = "native-cuda")]
        let cuda_env_policy = nxrt_ep_api::offload::DeviceOffloadPolicy::from_env();
        #[cfg(feature = "native-cuda")]
        let memory_strategy_overrides = memory_strategy_overrides_from_cuda_env(cuda_env_policy);
        #[cfg(not(feature = "native-cuda"))]
        let memory_strategy_overrides = MemoryStrategyOverrides::default();
        let native_cuda_load = explicit_cuda.is_none()
            && matches!(
                native_device,
                crate::native_decode::NativeDecodeDevice::Cuda { .. }
            );
        // #971: on the native CPU path the MatMulNBits kernel builds a resident
        // dequantised f32 weight cache for models whose quantisation takes the
        // f32 decode path. That cache is held for the whole session, so the plan
        // must account for it as real resident weight bytes. We ask the CPU EP
        // (which owns the kernel dispatch) how many extra bytes the cache costs,
        // rather than re-deriving the rule here where it would drift from the
        // kernel (#947). CUDA decode uses different kernels, so it never applies.
        //
        // #1056: the weight-transpose cache is the third such buffer. It holds
        // one full `K x N` f32/f16 copy per transposed constant weight for the
        // session (populated on all platforms by `Gemm` with `transB`, and on
        // Apple also by `MatMul`). We ask the CPU EP to predict its bytes from
        // the same graph and fold them into the resident total, so the single
        // admission verdict below governs it alongside the other two.
        let retained_bytes = cpu_weight_cache_predicted_bytes;
        let mut resident_f32_cache_bytes = if native_cuda_load {
            0
        } else if let Some(planning) = &cpu_planning {
            planning.graph().map_or(0, retained_bytes)
        } else {
            // Preserve the existing plugin/non-CPU best-effort boundary.
            match nxrt_loader::load_model(&model_directory.model_path, &config.onnx_load_limits) {
                Ok(graph) => retained_bytes(&graph),
                Err(error @ nxrt_loader::LoaderError::LoadLimit { .. }) => {
                    return Err(error.into());
                }
                Err(_) => 0,
            }
        };
        if !native_cuda_load && let Some(product) = prepared.hosted_workflow() {
            let decoder = product.hosted_decoder()?;
            match product {
                crate::pipeline::HostedWorkflowSource::Keyed(product) => {
                    for (name, model) in &product.graphs {
                        if name != decoder {
                            resident_f32_cache_bytes = resident_f32_cache_bytes
                                .checked_add(retained_bytes(&model.graph))
                                .context("prepared auxiliary cache planning overflows")?;
                        }
                    }
                }
                crate::pipeline::HostedWorkflowSource::Files(product) => {
                    // Every structured component executor has independent mutable
                    // caches, including the bound decoder sibling. Its immutable
                    // initializer store is shared with the core, never charged twice.
                    for path in product.directory.model_paths.values() {
                        let files = product.weights.for_graph(path)?;
                        let planning = super::super::fixed_weights::CpuPlanningGraph::load(
                            path,
                            files.map_or(&[][..], |files| files.containers.as_slice()),
                            fixed_mapping_admission
                                .as_ref()
                                .context(
                                    "CPU hosted workflow has no real source mapping admission",
                                )?
                                .clone(),
                            &config.onnx_load_limits,
                        )?;
                        let graph = planning.graph().map_err(|error|anyhow::anyhow!("plan original hosted mutable cache for '{}': {error}; correct that component source before loading",path.display()))?;
                        resident_f32_cache_bytes = resident_f32_cache_bytes
                            .checked_add(retained_bytes(graph))
                            .context("original hosted mutable cache planning overflows")?;
                    }
                }
            }
        }

        // These borrowed descriptors are planning-only. Release their actual
        // backing before final SessionBuilder opens its own admitted store.
        drop(cpu_planning);
        let explicit_vram_bytes = matches!(config.limits.vram_limit, ResourceLimit::Bytes(_));
        // Native CUDA enables the managed no-spill default with dynamic lending.
        // Other backends keep the explicit byte-limit policy.
        #[cfg(feature = "native-cuda")]
        let managed_vmm = if native_cuda_load {
            dynamic_lending_enabled()
        } else {
            explicit_vram_bytes
        };
        #[cfg(not(feature = "native-cuda"))]
        let managed_vmm = explicit_vram_bytes;
        let memory_strategy_plan = build_memory_strategy_plan(MemoryStrategyPlanInput {
            config: &config,
            resolved_vram_bytes,
            residency_ceiling_bytes,
            model_weight_bytes,
            resident_f32_cache_bytes,
            kv_config: governor_kv_config,
            graph: graph_memory,
            required_device_non_weight_bytes,
            minimum_useful_weight_budget_bytes,
            #[cfg(feature = "native-cuda")]
            default_dynamic_device_budget_bytes: Some(
                nxrt_ep_api::offload::DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES,
            ),
            #[cfg(not(feature = "native-cuda"))]
            default_dynamic_device_budget_bytes: None,
            inferred_policy_enabled: managed_vmm || explicit_vram_bytes,
            managed_vmm,
            overrides: memory_strategy_overrides,
            advisory_only: !native_cuda_load,
            // #864: on Windows/WDDM the OS shared-memory fallback pages over-budget
            // weights from host RAM over PCIe, ~30x faster than managed streaming
            // for the single-touch decode pattern. Gate the auto-disable on that
            // platform property (cfg!(windows)); on Linux there is no such fallback
            // so managed streaming stays the only over-budget path (#783).
            shared_memory_weight_fallback: cfg!(windows),
            force_managed_weight_streaming: force_managed_weight_streaming_enabled(),
        });
        log_memory_strategy_plan(&memory_strategy_plan, "single_model_native");
        // Capture the plan once for every CPU cache family it predicts, including
        // providers used by plugin/CUDA fallback. Loading a second model cannot
        // mutate this verdict; shared process byte ceilings remain shared.
        let cache_retention =
            nxrt_ep_cpu::CpuCacheRetention::new(memory_strategy_plan.f32_weight_cache_admitted);
        #[cfg(feature = "native-cuda")]
        let cuda_offload_resolution = if explicit_cuda.is_some() {
            None
        } else {
            cuda_offload_resolution_from_plan(&native_device, &memory_strategy_plan)
        };
        #[cfg(feature = "native-cuda")]
        let cuda_offload_policy = cuda_offload_resolution.map(|resolution| resolution.policy);
        #[cfg(feature = "native-cuda")]
        let governed_physical_pool = uses_governed_physical_pool(
            cuda_offload_resolution,
            dynamic_lending_enabled(),
            nxrt_cuda_memory::vmm_allocator::production_physical_pool_enabled(),
        );
        #[cfg(feature = "native-cuda")]
        let weight_reservation_bytes = cuda_weight_startup_reservation(
            model_weight_bytes,
            cuda_offload_resolution,
            governed_physical_pool,
            governor_kv_config.page_size_bytes,
        );
        #[cfg(feature = "native-cuda")]
        tracing::info!(
            // The device actually resolved, not the compiled-in feature. This
            // line used to say "CUDA" on every run of a CUDA-enabled build,
            // including ones that resolved to the CPU because the model declared
            // no execution provider -- which reads as confirmation that you are
            // on the GPU when you are not (#1064).
            device = ?native_device,
            managed_no_spill = cuda_offload_resolution
                .is_some_and(|resolution| resolution.policy.managed_no_spill),
            dynamic_lending = dynamic_lending_enabled(),
            governed_physical_pool,
            weight_reservation_bytes,
            "resolved device-memory strategy before governor creation"
        );
        #[cfg(not(feature = "native-cuda"))]
        let weight_reservation_bytes = device_weight_reservation_for(
            model_weight_bytes,
            None,
            governor_kv_config.page_size_bytes,
        );
        // The configured plugin charges real allocations to this same ledger.
        let weight_reservation_bytes = if explicit_cuda.is_some() {
            0
        } else {
            weight_reservation_bytes
        };
        let governor = Arc::new({
            let _span = nxrt_tracer::prof_span!("engine.resource_governor");
            EngineResources::new_with_shared_cpu_derived_weights(
                config.limits.clone(),
                config.allow_runtime_override,
                governor_kv_config,
                model_weight_bytes,
                weight_reservation_bytes,
                native_device.cuda_index(),
                authority_provider,
                Some(authority_domain),
                host_planning,
                shared_cpu_derived_weights,
            )
            .context("initialize Native Resource Governor/process admission; release Host owners or increase the configured memory budget")?
        });
        use nxrt_ep_api::abi::PluginDeviceGeometry;
        let explicit_geometry = explicit_cuda.as_ref().map(|_| {
            if prepared.is_imported()
                || decoder_abi.is_some_and(|io| {
                    io.state_groups
                        .iter()
                        .any(|group| group.update == Some(nxrt_metadata::StateUpdate::Append))
                })
            {
                PluginDeviceGeometry::Symbolic
            } else {
                PluginDeviceGeometry::Static
            }
        });
        anyhow::ensure!(
            explicit_geometry != Some(PluginDeviceGeometry::Symbolic)
                || (config.host_prefill.is_none()
                    && config.host_placement.is_none()
                    && config.fixed_pipeline.is_none()),
            "symbolic explicit CUDA prefill requires a single strict decoder; remove Host prefill, placement or split execution"
        );
        let declared_outputs = if explicit_geometry == Some(PluginDeviceGeometry::Symbolic)
            && let Some(io) = decoder_abi
        {
            if let Some(hidden) = io.hidden_output.as_deref() {
                require_authored_symbolic_cuda_hidden_role(&metadata, hidden)?;
            }
            if prepared.is_imported() {
                prepared.configured_cuda_gguf_outputs().context(
                    "configured Native CUDA bare GGUF requires its admitted FP16 graph proof; prepare the source again",
                )?.clone()
            } else {
                declared_symbolic_cuda_outputs(
                    &model_directory.model_path,
                    &config.onnx_load_limits,
                    io,
                )?
            }
        } else {
            Default::default()
        };
        let native_device = match explicit_cuda {
            Some(selection) => crate::NativeDecodeDevice::TrustedDevicePlugin(selection.spec(
                governor.device_authority(),
                explicit_geometry.expect("explicit CUDA owns its geometry"),
            )?),
            None => native_device,
        };
        use crate::native_decode::NativeDecodeSession;
        let retained_amd_budget = if NativeDecodeSession::requests_retained_amd(&native_device) {
            let backing_limit =
                super::super::prepared_import::retained_amd_backing_limit(operator_vram_limit)?;
            if prepared.is_imported() {
                anyhow::ensure!(
                    prepared.retained_amd_gguf_budget() == Some(backing_limit)
                        && shared_decoder_source.is_none(),
                    "retained AMD bare GGUF requires the prepared FP16 decoder, original keyed weights and its pinned Device ceiling; prepare the original source again instead of supplying a replacement decoder"
                );
            }
            anyhow::ensure!(
                config
                    .native_device
                    .as_ref()
                    .is_some_and(NativeDecodeSession::requests_retained_amd)
                    && config.mmproj.is_none()
                    && config.host_placement.is_none()
                    && config.host_prefill.is_none()
                    && config.fixed_pipeline.is_none()
                    && config.native_shared_kv_axes.is_none()
                    && config.native_state_files == crate::NativeStateFilePolicy::Disabled
                    && config.startup_lora.is_empty()
                    && config.draft_model.is_none()
                    && matches!(config.speculative_mode, SpeculativeMode::None)
                    && matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null)
                    && metadata
                        .pipeline
                        .as_ref()
                        .is_some_and(|pipeline| pipeline.additional_workflows.is_empty()),
                "retained AMD generation requires an explicit trusted plugin and one buffered-text decoder without split placement, snapshots, connectors, adapters or speculative sidecars"
            );
            Some(backing_limit)
        } else {
            None
        };
        let startup_sources = if config.startup_lora.is_empty() {
            None
        } else {
            let service = native_adapter_service
                .as_deref()
                .context("startup LoRA target service was not admitted")?
                .clone();
            let cache_max_entries = config.adapter_cache_max_entries.map_or(
                crate::pipeline::DEFAULT_ADAPTER_CACHE_ENTRIES,
                std::num::NonZeroUsize::get,
            );
            let sources = crate::pipeline::register_startup_lora(
                service,
                &config.startup_lora,
                governor.memory(),
                config.startup_lora_init_without_apply,
                cache_max_entries,
            )?;
            Some(sources)
        };
        if scoped_startup.is_some() {
            // Package metadata remains a portable, package-relative document.
            // StartupSources owns canonical external files and their real roots;
            // its runtime catalogue is published by NativeAdapterRuntime below,
            // exactly as for ordinary ONNX startup registrations. Never copy
            // those external locations into the package adapters namespace.
            nxrt_metadata::validate_metadata(&metadata).map_err(|errors| {
                anyhow::anyhow!("original-source package metadata is invalid before runtime adapter publication: {}",errors.join("; "))
            })?;
        }
        let native_adapter_plan = native_adapter_service
            .map(|service| {
                crate::pipeline::NativeAdapterPlan::inspect(
                    &model_directory.root,
                    service,
                    governor.memory(),
                    startup_sources,
                )
            })
            .transpose()?;
        if let Some(plan) = &native_adapter_plan
            && let Some(imported) = prepared.import()
            && let Some(product) = &imported.adapter_product
        {
            product.validate_requested(plan.sources())?;
        }
        let mut scheduler_config = config.scheduler.clone();
        // The native pool carries no per-layer geometry, so it holds only
        // bookkeeping. Its size is a fixed bound rather than a budget
        // derivation: the table pre-creates one `Page` per slot, so deriving
        // the count from a memory budget would build hundreds of millions of
        // empty structs for storage that is never allocated.
        let native_kv_pages = BOOKKEEPING_POOL_PAGES;
        populate_scheduler_bytes_per_token(&mut scheduler_config, governor_kv_config)?;
        let connector = {
            let _span = nxrt_tracer::prof_span!("engine.connector_bridge");
            build_connector_bridge(&config.kv_connector, &model_directory, kv_model.as_ref())?
        };
        let startup_trace = nxrt_tracer::profile::tracing_enabled()
            .then(crate::runtime_trace::context)
            .flatten();
        let resolved_native_proposer =
            resolve_native_mtp_proposer_config(&metadata, &model_directory, &config)?;
        anyhow::ensure!(
            retained_amd_budget.is_none() || resolved_native_proposer.is_none(),
            "retained AMD generation does not admit a proposer; disable automatic MTP and use ordinary buffered text"
        );
        anyhow::ensure!(
            declared_outputs.hidden.is_none() || resolved_native_proposer.is_none(),
            "symbolic CUDA hidden outputs support embeddings, not MTP conditioning; disable automatic MTP or select Native CPU"
        );
        let requires_history_replay = resolved_native_proposer
            .as_ref()
            .is_some_and(ResolvedMtpConfig::needs_target_history_replay);
        let named_private_host = metadata.pipeline.as_ref().is_some_and(|pipeline| {
            pipeline.additional_workflows.values().any(|program| {
                program.storage_policy == nxrt_metadata::WorkflowStoragePolicy::PrivateHost
            })
        });
        if config.host_prefill.is_some() || config.fixed_pipeline.is_some() {
            anyhow::ensure!(
                config.host_prefill.is_none() || config.fixed_pipeline.is_none(),
                "select either phase placement or layer placement"
            );
            anyhow::ensure!(
                config.host_placement.is_none()
                    && config.gguf_import.fixed_attention
                    && prepared.import().is_some()
                    && matches!(&native_device, crate::NativeDecodeDevice::Plugin {
                        require_full_graph: true, dimension_overrides, ..
                    } if dimension_overrides.is_empty())
                    && native_adapter_plan.is_none()
                    && matches!(config.speculative_mode, SpeculativeMode::None)
                    && crate::config::resolve_native_decode_batch(config.native_decode_batch)? == 1,
                "split execution requires a fixed-attention import and a single strict plugin decoder without speculative decoding, dimension overrides, adapters or a second placement"
            );
        }
        let target_cpu_resources = if config.host_placement.is_some()
            || requires_history_replay
            || named_private_host
            || matches!(
                prepared.hosted_workflow(),
                Some(crate::pipeline::HostedWorkflowSource::Files(_))
            ) {
            governor.managed_cpu_memory_resources(cache_retention.clone())
                .context("bind original Host payload ownership required by host placement, historical replay, a declared private program, or hosted structured execution before loading the target")?
        } else {
            governor.cpu_memory_resources(cache_retention.clone())
        };
        let windowed_cuda = config
            .gguf_import
            .windowed_cuda_image_max_peak_kv_bytes
            .is_some();
        let (native_session, prefill_session, pipeline) = {
            let _span = nxrt_tracer::prof_span!("engine.native_session_load");
            let decoder_source = shared_decoder_source.unwrap_or_else(|| prepared.native_source());
            let options = crate::native_decode::NativeDecodeLoadOptions {
                onnx_load_limits: &config.onnx_load_limits,
                state_scope: crate::ProcessorAllocationScope::external_host(
                    Arc::new(governor.memory().clone()),
                    &governor.allocation_registry(),
                )?,
                parameter_overlay_sources: native_adapter_plan
                    .as_ref()
                    .map_or(&[], |plan| plan.sources()),
                keyed_weight_files,
                external_mapping_admission: fixed_mapping_admission.clone(),
                cpu_resources: target_cpu_resources,
                #[cfg(feature = "native-cuda")]
                cuda_offload_policy,
                #[cfg(feature = "native-cuda")]
                cuda_memory_governor: std::sync::Arc::new(governor.memory().clone()),
                #[cfg(feature = "native-cuda")]
                process_memory_manager: governor.allocation_registry(),
                io: metadata.decoder_io(),
                metadata_max_len: metadata
                    .model
                    .as_ref()
                    .and_then(|model| model.max_sequence_length),
                key_sequence_lengths_policy: crate::decode::key_sequence_lengths_policy(&metadata),
                decode_precision: config.decode_precision,
                decode_batch: if prepared.retained_amd_gguf_budget().is_some() {
                    Some(1)
                } else {
                    config.native_decode_batch
                },
            };
            let prefill = if let Some(policy) = config.host_prefill.as_ref() {
                let mut prefill_options = options.clone();
                prefill_options.cpu_resources = governor
                    .managed_cpu_memory_resources(cache_retention.clone())
                    .context("fund Host prefill from the decoder memory authority")?;
                let worker = crate::native_decode::NativeDecodeSession::load_placed(
                    decoder_source.clone(),
                    crate::NativeDecodeDevice::Cpu,
                    prefill_options,
                    Some(policy.placement.as_ref()),
                )
                .context("load the Host prefill executor")?;
                Some((worker, policy))
            } else {
                None
            };
            let pipeline = config
                .fixed_pipeline
                .as_ref()
                .map(|policy| {
                    prepared.online_pipeline(
                        policy,
                        native_device.clone(),
                        governor.managed_cpu_memory_resources(cache_retention.clone())?,
                        options.state_scope.clone(),
                    )
                })
                .transpose()?;
            let target = if let Some(backing_limit) = retained_amd_budget {
                NativeDecodeSession::load_retained_amd(
                    decoder_source,
                    native_device.clone(),
                    options,
                    config.context_limit.map(std::num::NonZeroUsize::get),
                    backing_limit,
                )
            } else if windowed_cuda {
                crate::native_decode::NativeDecodeSession::load_strict_eager_cuda(
                    decoder_source,
                    native_device.clone(),
                    options,
                )
            } else if explicit_geometry == Some(PluginDeviceGeometry::Symbolic) {
                crate::native_decode::NativeDecodeSession::load_symbolic_cuda_resident(
                    decoder_source,
                    native_device.clone(),
                    options,
                )
            } else {
                crate::native_decode::NativeDecodeSession::load_placed(
                    decoder_source,
                    native_device.clone(),
                    options,
                    config.host_placement.as_deref(),
                )
            }
            .context("Failed to load native decoder session")?;
            if let Some(expected) = &declared_outputs.indexed_logits {
                let name = target.logits_output_name();
                let output = target
                    .inference_session()
                    .outputs()
                    .iter()
                    .find(|port| port.name == name)
                    .with_context(|| format!("indexed CUDA prefill is missing its declared logits output '{name}'; correct the decoder logits role"))?;
                anyhow::ensure!(
                    output.shape == *expected,
                    "indexed CUDA logits '{name}' compiled to {:?} instead of the declared single-row shape {expected:?}; export matching batch, row and vocabulary extents",
                    output.shape
                );
            }
            if let Some((name, width)) = &declared_outputs.hidden {
                let output = target.inference_session().outputs().iter().find(|port| &port.name == name)
                    .with_context(|| format!("symbolic CUDA prefill omitted declared hidden output '{name}'; correct the decoder role"))?;
                anyhow::ensure!(
                    output.shape.last() == Some(&nxrt_ir::Dim::Static(*width)),
                    "symbolic CUDA hidden output '{name}' compiled to {:?} instead of a query-aligned output with declared feature width {width}; export matching hidden extents",
                    output.shape
                );
            }
            if windowed_cuda {
                anyhow::ensure!(
                    target.commits_on_demand(),
                    "disposable windowed CUDA image generation requires the governed on-demand Device allocator; enable managed CUDA memory or select the Native CPU worker"
                );
            }
            (target, prefill, pipeline)
        };
        let native_adapters = native_adapter_plan
            .map(|plan| {
                let catalogue = plan.resolve(&native_session, governor.memory())?;
                let mut runtime = crate::pipeline::NativeAdapterRuntime::new(
                    catalogue,
                    std::rc::Rc::new(governor.memory().clone()),
                );
                if let Some(max_entries) = config.adapter_cache_max_entries {
                    runtime = runtime.with_max_entries(max_entries.get());
                }
                runtime.preload_startup()?;
                Ok::<_, anyhow::Error>(runtime)
            })
            .transpose()?;
        let mut native_session = native_session;
        if explicit_geometry == Some(PluginDeviceGeometry::Static) {
            native_session.admit_explicit_fixed_cuda_turns()?;
        }
        if connector.is_active() {
            anyhow::ensure!(
                native_adapters.is_none()
                    && kv_model
                        .as_ref()
                        .is_some_and(|model| native_session.admits_connector(model)),
                "Native KV connectors require unconditioned dynamic attention state with uniform head geometry and per-component storage types"
            );
        }
        if prepared
            .import()
            .is_some_and(|import| import.fixed_attention)
            && native_adapters.is_none()
        {
            native_session.fixed_prefix_identity = prepared.execution_identity();
        }
        native_session.fixed_pipeline = pipeline;
        native_session.prefill_load = config.prefill_load.clone();
        if let Some((mut worker, policy)) = prefill_session {
            worker.fixed_prefix_identity = native_session.fixed_prefix_identity;
            native_session.install_host_prefill(worker, policy)?;
        }
        native_session.declare_target_verification(
            metadata
                .model
                .as_ref()
                .map_or(nxrt_metadata::TargetVerification::Sequential, |model| {
                    model.target_verification
                }),
        )?;
        #[cfg(target_os = "macos")]
        native_session.configure_retained_host_kv_allocator(|| {
            governor.managed_cpu_memory_resources(cache_retention.clone())
        })?;
        // Durable prefix blocks and state files need the same artifact
        // proof. Cache admission grants no authority to export a session.
        let tiered_config = config
            .tiered_prefix_config()?
            .filter(|_| native_session.supports_past_snapshots());
        let persistent = tiered_config
            .as_ref()
            .is_some_and(nxrt_kv::TieredPrefixConfig::persists);
        let state_files = config.native_state_files != crate::NativeStateFilePolicy::Disabled;
        anyhow::ensure!(
            config.native_state_files != crate::NativeStateFilePolicy::Required
                || native_session.supports_past_snapshots(),
            "native_state_files requires host-owned decoder state; select a host-state executor or disable Native state files"
        );
        let content = if persistent || (state_files && native_session.supports_past_snapshots()) {
            let digest = crate::state_identity::decoder_identity(
                &model_directory,
                &metadata,
                &tokenizer,
                config.decode_precision,
                native_session.inference_session().graph(),
                &graph_weights,
                &config.onnx_load_limits,
            )
            .context("identify the Native decoder for state files or persistent prefixes, check model assets and external weight ranges")?;
            Some(digest)
        } else {
            None
        };
        if state_files {
            native_session.state_identity = content;
        }
        let tiered_prefix_identity = crate::native_decode::TieredPrefixIdentity {
            content,
            execution: prepared.execution_identity(),
        };
        // #1362: a prefill forward's activations scale with the tokens in it, so
        // an unchunked prompt makes peak device memory a function of prompt
        // On Native CPU, default to 1024-token prefill chunks (overridable via
        // `NXRT_CPU_PREFILL_CHUNK_SIZE`, `0` disables) so long-context
        // prompts keep intermediate activations bounded while amortizing
        // weight-streaming and per-chunk overhead.
        let effective_chunk = if native_session.inference_session().device_id().device_type
            == nxrt_ir::DeviceType::Cpu
            && !native_session.has_plugin_fused()
        {
            match std::env::var("NXRT_CPU_PREFILL_CHUNK_SIZE") {
                Ok(raw) => raw.trim().parse::<usize>().ok().filter(|&n| n > 0),
                Err(_) => Some(1024),
            }
        } else {
            None
        };
        native_session.set_prefill_chunk_size(effective_chunk);
        #[cfg(feature = "native-cuda")]
        let cuda_offload_policy = reconcile_cuda_offload_budget_after_native_load(
            &native_session,
            metadata
                .model
                .as_ref()
                .and_then(|model| model.max_sequence_length),
            // Native CUDA load always has a measured device capacity, so the
            // resolved VRAM budget is `Some`. `unwrap_or(0)` only guards the
            // impossible unknown-device-on-CUDA case.
            governor.snapshot().resolved_limits.vram_bytes.unwrap_or(0),
            model_weight_bytes,
            cuda_offload_resolution,
        )?;
        // End the second budget.
        //
        // The execution provider is built before this governor exists, so a
        // standing pool it keeps -- the CUDA weight-residency cache -- sized
        // itself from an operator figure or a default that answered to nobody.
        // Grant the KV pool most of a card, let residency default to a fraction
        // of it, and both are individually satisfied while the device is
        // oversubscribed.
        //
        // This is only correct because the ledger's device tier is now the
        // device rather than the KV sub-budget. Charging a weights pool to a
        // tier that meant "bytes KV may have" would have taken the room out of
        // KV's allowance and counted weights twice.
        //
        // A refusal here is the point: it says the model does not fit while
        // there is still a load to fail, rather than at an allocation somewhere
        // unrelated later.
        // End the allocator double count.
        //
        // The fixed reservation covers weights *and* activations *and* runtime
        // overhead, taken before any session existed because nothing else
        // accounted for them. An allocator that commits on demand accounts for
        // the weights itself, granule by granule, as they are actually
        // allocated -- so holding a reservation for them too charges the same
        // memory twice and the tier reads high by the weight size.
        //
        // Only the weight portion is released. Activations and ONNX Runtime's
        // internal overhead do not flow through our allocator, so nothing else
        // is accounting for those and the reservation is still the only thing
        // that knows about them.
        if native_session.commits_on_demand() {
            let weights = governor.snapshot().breakdown.model_weights_bytes;
            let released = governor
                .plan()
                .release(Holder::FixedDeviceReservation, weights);
            if released > 0 {
                tracing::debug!(
                    "released {released} bytes of the fixed device reservation: the allocator \
                     commits on demand and charges the ledger for the model's weights as it \
                     maps them, so reserving for them as well counted the same memory twice"
                );
            }
        }
        // End the residency double count.
        //
        // With CUDA weight offload and the VMM arena off, the "model weights"
        // portion of the fixed reservation is the residency budget: the device
        // will hold at most that much of the package at once. The CUDA EP then
        // adopts the same budget as the residency cache lease it owns. Leaving
        // the fixed claim live while adoption calls `reserve` asks the ledger
        // for the exact bytes it already charged, producing the #704 refusal.
        //
        // Release the startup placeholder only on the CUDA offload path, where
        // the provider is about to take over the same device claim. Non-CUDA
        // providers do not hold this residency cache, and VMM has already
        // released the weight portion above because its allocator records real
        // commits instead of a standing weight budget.
        #[cfg(feature = "native-cuda")]
        if matches!(
            native_device,
            crate::native_decode::NativeDecodeDevice::Cuda { .. }
        ) && cuda_offload_policy.is_some_and(|policy| policy.enabled)
            && !native_session.commits_on_demand()
        {
            let weights = governor.snapshot().breakdown.model_weights_bytes;
            let released = governor
                .plan()
                .release_fixed_device_reservation_for_provider_pool(weights);
            if released > 0 {
                tracing::debug!(
                    "released {released} bytes of the fixed device reservation: CUDA weight \
                     offload will adopt the same bytes as the residency cache lease, so keeping \
                     both claims would double-count the cache budget"
                );
            }
        }
        let governed_pool_bytes = governor
            .plan()
            .adopt_provider_pool(&native_session, Holder::WeightResidency)
            .context(
                "the native execution provider holds a standing device pool the governor cannot \
                 grant alongside the model's other claims; lower \
                 NXRT_WEIGHT_OFFLOAD_DEVICE_BYTES or raise the device limit",
            )?;

        if governed_pool_bytes > 0 {
            tracing::debug!(
                bytes = governed_pool_bytes,
                "native execution provider pool is now governed"
            );
        }
        let weight_placement = plan_static_weight_placement(
            native_session.inference_session(),
            config.device_policy,
            governed_pool_bytes,
        )?;
        if let Some(report) = &weight_placement {
            tracing::info!(
                device_bytes = report.device_bytes,
                host_bytes = report.host_bytes,
                "computed static weight placement plan; enforcement is not wired yet"
            );
        }
        // Charge the fixed-size recurrent state a hybrid decoder keeps --
        // `conv_state` and `recurrent_state` for the linear-attention layers.
        //
        // Unlike KV it cannot be rewound, recomputed or shared, so a sequence
        // either keeps it or ends. It was allocated and charged to nothing.
        //
        // One instance, not one per concurrent sequence: native decode runs a
        // single serialized session, and other sequences retain tokens and are
        // re-prefilled rather than each holding a live state tensor. Multiplying
        // by the scheduler's batch size would reserve up to 32x memory that is
        // never allocated, and refuse models that fit.
        //
        // The tier comes from the session, because it is a fact about the
        // running system rather than about the holder: CPU state is host memory,
        // a CUDA session's fixed-state bindings are on the device.
        //
        // Zero for a decoder with no recurrent layers, which is most of them,
        // and takes no lease.
        let (recurrent_bytes, recurrent_tier) = native_session
            .recurrent_state_reservation()
            .context("sizing the decoder's fixed recurrent state")?;
        governor
            .plan()
            .reserve_on(Holder::RecurrentState, recurrent_tier, recurrent_bytes)
            .map_err(|error| {
                anyhow::anyhow!(
                    "cannot reserve {recurrent_bytes} bytes of recurrent state on \
                     {recurrent_tier:?}: {error}; raise the limit for that tier"
                )
            })?;
        // The KV the native path actually uses. Its page table carries no
        // storage, so unlike the ONNX Runtime path nothing else leases this.
        // Sized at full context because a lease is a reservation: charging the
        // current length would admit a sequence the device cannot carry to its
        // limit and discover that mid-generation.
        let native_kv_capacity = native_session
            .cuda_kv_debug_stats()
            .map(|stats| (stats.hard_max_len, stats.max_len_source));
        let native_kv_max_context = native_kv_reservation_max_context(
            native_kv_capacity,
            metadata
                .model
                .as_ref()
                .and_then(|model| model.max_sequence_length),
        );
        match native_kv_max_context {
            Some((max_context, max_context_source)) => {
                let (native_kv_bytes, native_kv_tier) = native_session
                    .kv_reservation(max_context)
                    .context("sizing the decoder's KV tensors")?;
                if native_session.commits_on_demand() {
                    // The allocator maps physical memory as the sequence grows
                    // and charges the ledger for each granule, so the worst
                    // case is a ceiling to check rather than a claim to hold.
                    //
                    // Holding it would refuse models a short conversation never
                    // grows into -- 768 MiB per sequence on a 32K-context 0.5B
                    // model -- which on a small machine is the difference
                    // between running and not.
                    let headroom = governor.plan().available_on(native_kv_tier);
                    if native_kv_bytes > headroom {
                        tracing::warn!(
                            "one sequence at {max_context} tokens of context needs \
                             {native_kv_bytes} bytes of KV on {native_kv_tier:?} but only \
                             {headroom} bytes are free; the allocator commits on demand so this \
                             loads, and a conversation that grows into the full context will be \
                             refused a page at a time rather than at load"
                        );
                    }
                } else {
                    governor
                        .plan()
                        .reserve_on(Holder::NativeKvCache, native_kv_tier, native_kv_bytes)
                        .map_err(|error| {
                            anyhow::anyhow!(
                                "cannot reserve {native_kv_bytes} bytes of KV for one sequence at \
                                 {max_context} tokens of context on {native_kv_tier:?}: {error}; \
                                 KV max length source: {max_context_source}; raise the limit for \
                                 that tier, set NXRT_CUDA_KV_MAX_LEN lower when supported, \
                                 or re-export the model with a shorter declared context"
                            )
                        })?;
                }
            }
            // Refusing to load would be the strict reading, but the model runs
            // fine and the only loss is that this holder is missing from the
            // ledger -- which is where it was before this existed. Warn rather
            // than reserve a guessed figure, which would be worse than a known
            // gap because it would look accounted for.
            None => tracing::warn!(
                "inference metadata declares no max_sequence_length, so the decoder's KV \
                 tensors cannot be sized and are not charged to the memory ledger; tier \
                 totals will understate device use by one sequence's KV"
            ),
        }
        #[cfg(feature = "native-cuda")]
        if native_session.supports_independent_cuda_owner() {
            native_session.attach_cuda_owner_leases(governor.plan().take_cuda_owner_leases());
        }
        // Join the runtime and its execution providers to the engine's timeline.
        // Without this their spans are recorded into a disabled context and
        // `native.session_run` exports as one opaque block.
        let trace = startup_trace.or_else(crate::runtime_trace::context);
        if let Some(trace) = trace {
            native_session.set_trace_context(trace);
        }
        // Pure Host proposal policies need no model holder. Independent Draft
        // and MTP use one typed physical owner, resolved before publication.
        let shared_kv_mode = match &config.speculative_mode {
            SpeculativeMode::PromptLookup { .. }
            | SpeculativeMode::NgramSimple(_)
            | SpeculativeMode::NgramMap(_)
            | SpeculativeMode::NgramMod(_) => config.speculative_mode.clone(),
            _ => SpeculativeMode::None,
        };
        // The declared MTP head executes through the same selected Native
        // component backend as ordinary workflow graphs.
        let mtp = load_native_mtp_proposer(
            NativeMtpPackage {
                onnx_load_limits: &config.onnx_load_limits,
                directory: &model_directory,
                graph_weights: &graph_weights,
                portable_files: native_session.state_identity.is_some(),
                file_policy: config.native_state_files,
                target: &native_session,
                mapping_admission: fixed_mapping_admission,
                target_initializers: Arc::clone(
                    native_session.inference_session().initializer_store(),
                ),
            },
            &native_device,
            || {
                Ok(crate::speculative::DraftProjection {
                    device: match native_device.cuda_index() {
                        Some(index) => crate::speculative::DraftProjectionDevice::Cuda { index },
                        None => crate::speculative::DraftProjectionDevice::Cpu,
                    },
                    cpu_resources: governor
                        .managed_cpu_memory_resources(cache_retention.clone())?,
                })
            },
            resolved_native_proposer,
        )?;
        if config.native_state_files == crate::NativeStateFilePolicy::Required
            && let Some(model) = &mtp
        {
            model
                .require_native_execution_state()
                .context("native_state_files=Required needs an admitted Native MTP provider")?;
        }
        let draft = config
            .draft_model
            .as_ref()
            .map(|path| -> anyhow::Result<_> {
                let directory = ModelDirectory::load(path).with_context(|| {
                    format!(
                        "resolve independent Native Draft package {}",
                        path.display()
                    )
                })?;
                let vocabulary = super::super::native_proposer::NativeDraftVocabulary::graph_size(
                    &native_session,
                    metadata.model.as_ref().and_then(|model| model.vocab_size),
                    "target",
                )?;
                let scope = crate::ProcessorAllocationScope::external_host(
                    Arc::new(governor.memory().clone()),
                    &governor.allocation_registry(),
                )?;
                let model = super::super::native_proposer::NativeDraftExecutor::load_package(
                    &directory,
                    &native_session,
                    &tokenizer,
                    vocabulary,
                    &config,
                    super::super::native_proposer::NativeDraftLoadResources {
                        onnx_load_limits: config.onnx_load_limits,
                        cpu: governor.managed_cpu_memory_resources(cache_retention.clone())?,
                        mapping: Some(governor.mapping_admission()),
                        scope,
                        #[cfg(feature = "native-cuda")]
                        governor: Arc::new(governor.memory().clone()),
                        #[cfg(feature = "native-cuda")]
                        process: governor.allocation_registry(),
                    },
                )?;
                Ok(Arc::new(model))
            })
            .transpose()?;
        let eagle = if let SpeculativeMode::Eagle3(eagle) = &config.speculative_mode {
            let target_output_vocabulary =
                super::super::native_proposer::NativeDraftVocabulary::graph_size(
                    &native_session,
                    metadata.model.as_ref().and_then(|model| model.vocab_size),
                    "EAGLE target",
                )?;
            Some(std::rc::Rc::new(
                super::super::native_eagle::NativeEagleExecutor::load_package(
                    eagle,
                    &mut native_session,
                    &graph_weights,
                    super::super::native_eagle::NativeEagleLoadResources {
                        onnx_load_limits: config.onnx_load_limits,
                        portable_files: config.native_state_files
                            != crate::NativeStateFilePolicy::Disabled,
                        target_output_vocabulary,
                        cpu: governor.managed_cpu_memory_resources(cache_retention.clone())?,
                        mapping: Some(governor.mapping_admission()),
                        scope: crate::ProcessorAllocationScope::external_host(
                            Arc::new(governor.memory().clone()),
                            &governor.allocation_registry(),
                        )?,
                    },
                )?,
            ))
        } else {
            None
        };
        let native_proposer = match (mtp, draft, eagle) {
            (Some(model), None, None) => Some(NativeProposerModel::Mtp(Box::new(model))),
            (None, Some(model), None) => Some(NativeProposerModel::Draft(model)),
            (None, None, Some(model)) => Some(NativeProposerModel::Eagle(model)),
            (None, None, None) => None,
            _ => anyhow::bail!(
                "Native configuration resolves multiple independent proposer owners; select exactly one Draft, MTP or EAGLE model"
            ),
        };
        if config.native_state_files == crate::NativeStateFilePolicy::Required {
            super::super::native_proposer_state::NativeProposerState::require_portable_supported(native_proposer.as_ref()).context("native_state_files=Required needs every loaded independent proposer complete portable codec")?;
        }
        let model_mode = match &native_proposer {
            Some(NativeProposerModel::Eagle(_)) => config.speculative_mode.clone(),
            Some(NativeProposerModel::Mtp(model)) => SpeculativeMode::Mtp(model.config.clone()),
            Some(NativeProposerModel::Draft(_))
                if matches!(
                    config.speculative_mode,
                    SpeculativeMode::None | SpeculativeMode::DraftModel
                ) =>
            {
                SpeculativeMode::DraftModel
            }
            _ => SpeculativeMode::None,
        };
        let speculative_mode = match (&shared_kv_mode, &model_mode, &config.speculative_mode) {
            (
                SpeculativeMode::None,
                SpeculativeMode::None,
                mode @ (SpeculativeMode::GgufMtp { .. }
                | SpeculativeMode::DFlash2 { .. }
                | SpeculativeMode::Dmtp { .. }
                | SpeculativeMode::GgufEagle3 { .. }),
            ) => mode.clone(),
            (SpeculativeMode::None, mode, _) => mode.clone(),
            (mode, SpeculativeMode::None, _) => mode.clone(),
            _ => anyhow::bail!(
                "Native metadata resolves conflicting shared-KV and model proposal policies; select one active speculative policy"
            ),
        };
        // Native CUDA can replace its conservative startup weight reservation
        // with the provider's smaller governed residency pool during load.
        // Size the scheduler only after that handoff so its static maximum does
        // not remain pinned to the single KV page deliberately left at startup.
        let scheduler =
            Scheduler::with_byte_budget(scheduler_config, governor.byte_budget_after_native_load());

        let workflow = match prepared.hosted_workflow() {
            Some(product) => Box::new(crate::pipeline::WorkflowRuntime::hosted_prepared(
                product,
                if windowed_cuda {
                    // The CPU projector and its embedding/position producer
                    // feed the eager decoder's explicit Host input bridge.
                    crate::NativeDecodeDevice::Cpu
                } else {
                    native_device.clone()
                },
                &memory_strategy_plan,
                &governor,
                &config,
            )?),
            None => Self::hosted_workflow_runtime(
                &model_directory,
                &metadata,
                EngineDecodeBackend::Native,
                &memory_strategy_plan,
                &governor,
                &config.onnx_load_limits,
            )?,
        };
        if matches!(
            prepared.hosted_workflow(),
            Some(crate::pipeline::HostedWorkflowSource::Files(_))
        ) {
            workflow.install_structured_decoder_sibling(&native_session)?;
        }
        native_session.standalone_token_decoder = prepared.import().is_some_and(|product| {
            product.paired_workflow.is_none() && product.windowed_image.is_none()
        });
        let trunk_gguf_sources = prepared
            .import()
            .map(|imp| imp.sources.clone())
            .unwrap_or_default();
        let trunk_supports_mtp = native_session
            .gguf_mtp_target_is_admitted()
            .context("resolve Native target verification capability for GGUF MTP")?;
        let trunk_supports_dflash2 = native_session.supports_dflash2_target()
            && native_session.batch_verification_is_admitted()?;
        let trunk_tap_layers = if trunk_supports_dflash2 {
            prepared
                .import()
                .map(|imp| imp.exported_tap_layers.clone())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| onnx_gguf_importer::speculative::DEFAULT_TAPS.to_vec())
        } else {
            Vec::new()
        };
        let tap_source = prepared
            .import()
            .map(|imp| imp.tap_source)
            .unwrap_or_default();
        let sidecar_load_context = Some(super::super::model::SidecarLoadContext {
            tap_source,
            device: native_device.clone(),
            context_limit: config.context_limit,
            gguf_import: config.gguf_import.clone(),
            onnx_load_limits: config.onnx_load_limits,
            trunk_gguf_sources: trunk_gguf_sources.clone(),
            trunk_tap_layers: trunk_tap_layers.clone(),
            trunk_supports_mtp,
        });
        let proposer_pool = build_sidecar_proposer_pool(
            &config,
            &native_device,
            &trunk_gguf_sources,
            (&trunk_tap_layers, tap_source),
            trunk_supports_mtp,
            trunk_supports_dflash2,
            &governor,
        )?;
        let tiered_prefix_store = tiered_config
            .map(|cfg| governor.open_tiered_prefix_store(cfg).map(Arc::new))
            .transpose()
            .context("open tiered prefix cache under the engine Host budget")?;
        if let Some(ref store) = tiered_prefix_store {
            let s = store.stats();
            tracing::info!(
                block_tokens = store.block_tokens(),
                ssd_blocks = s.ssd_blocks,
                ssd_bytes = s.ssd_bytes,
                "tiered RAM+SSD prefix block cache enabled"
            );
        }
        workflow.install_hosted_program_sources(&native_session)?;
        workflow.admit_named_programs()?;
        Ok(Box::new(Self {
            context_limit: config.context_limit,
            session_fork_origin: SessionForkOrigin::new(),
            workflow,
            decode_backend: EngineDecodeBackend::Native,
            metadata,
            metadata_hints,
            kv_cache: PagedKvCache::new(config.page_size, native_kv_pages),
            prefix_cache: RecurrentPrefixes::default(),
            kv_model,
            scheduler,
            governor,
            workflow_sessions: HashMap::new(),
            workflow_session_ids: SharedSessionIds::new(),
            native_session: Some(native_session),
            resident_decoder_state: Default::default(),
            native_adapters,
            weight_placement,
            memory_strategy_plan,
            native_sessions: HashMap::new(),
            native_active_session: None,
            native_active_cut: Default::default(),
            native_session_ids: SharedSessionIds::new(),
            native_access_counter: 0,
            native_default_session: None,
            native_retention: crate::engine::NativeSessionRetention::Lru(
                config.native_max_sessions,
            ),
            native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
            tiered_prefix_store,
            tiered_prefix_identity,
            native_proposer,
            proposer_pool,
            sidecar_load_context,
            tokenizer: Some(Arc::new(tokenizer)),
            fim_config,
            num_speculative_tokens: config.num_speculative_tokens.max(1),
            speculative_mode,
            #[cfg(any(test, feature = "test-output-staging"))]
            native_stream_test_gate: config.__test_hooks.native_stream_test_gate.clone(),
            #[cfg(feature = "workflow-test-support")]
            workflow_selection_test_gate: config.__test_hooks.workflow_selection_test_gate.clone(),
            last_speculative_stats: SpeculativeStats::default(),
            connector,
            external_kv_request: None,
            _prepared_model: None,
        }))
    }
}
