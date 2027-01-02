use super::*;

#[inline(never)]
pub(super) fn build_sidecar_proposer_pool(
    config: &EngineConfig,
    native_device: &crate::native_decode::NativeDecodeDevice,
    trunk_gguf_sources: &[nxrt_loader::AdmittedWeightSource],
    (trunk_tap_layers, tap_source): (&[usize], onnx_gguf_importer::speculative::HiddenTapSource),
    trunk_supports_mtp: bool,
    trunk_supports_dflash2: bool,
    governor: &Arc<EngineResources>,
) -> anyhow::Result<Arc<std::sync::Mutex<crate::speculative::pool::ProposerPool>>> {
    let mut pool = crate::speculative::pool::ProposerPool::new();
    if let Some(mtp_path) = &config.speculative_pool.mtp_sidecar {
        if !trunk_supports_mtp {
            anyhow::bail!(
                "cannot load --mtp-model '{}': target must export mtp_hidden_state and support prefix-equivalent verification with restorable state; load a compatible Native target",
                mtp_path.display()
            );
        }
        let runner = crate::native_speculative::gguf_mtp::GgufMtpRunner::load_from_gguf(
            mtp_path,
            trunk_gguf_sources,
            native_device.clone(),
            config.context_limit,
            &config.gguf_import,
            &config.onnx_load_limits,
            governor,
        )?;
        pool.install_mtp(runner);
    }
    if let Some(dflash_path) = &config.speculative_pool.dflash_sidecar {
        if !trunk_supports_dflash2 {
            anyhow::bail!(
                "cannot load --dflash-model '{}': target must export the drafter's block-input taps and support prefix-equivalent verification with state rewind or verify trajectories",
                dflash_path.display()
            );
        }
        let runner = crate::native_speculative::dflash2::DFlash2Runner::load_from_gguf(
            dflash_path,
            trunk_gguf_sources,
            (trunk_tap_layers, tap_source),
            native_device.clone(),
            &config.gguf_import,
            &config.onnx_load_limits,
            governor,
        )?;
        pool.install_dflash2(runner);
    }
    if let Some(eagle3_path) = &config.speculative_pool.eagle3_sidecar {
        if !trunk_supports_dflash2 {
            anyhow::bail!(
                "cannot load --eagle3-model '{}': trunk does not export hidden_tap_features and verify trajectories",
                eagle3_path.display()
            );
        }
        let runner = crate::native_speculative::eagle3::GgufEagle3Runner::load_from_gguf(
            eagle3_path,
            trunk_gguf_sources,
            (trunk_tap_layers, tap_source),
            native_device.clone(),
            config.context_limit,
            &config.gguf_import,
            &config.onnx_load_limits,
            governor,
        )?;
        pool.install_eagle3(runner);
    }
    pool.validate_mode(
        &config.speculative_mode,
        trunk_supports_mtp,
        trunk_supports_dflash2,
    )?;
    Ok(Arc::new(std::sync::Mutex::new(pool)))
}

#[derive(Clone, Debug, Default)]
pub(in super::super) struct DeclaredSymbolicCudaOutputs {
    pub(in super::super) indexed_logits: Option<Vec<nxrt_ir::Dim>>,
    pub(super) hidden: Option<(String, usize)>,
}

pub(in super::super) fn require_authored_symbolic_cuda_hidden_role(
    metadata: &InferenceMetadata,
    hidden: &str,
) -> anyhow::Result<()> {
    let authored = metadata.pipeline.as_ref().and_then(|pipeline| {
        let workflow = &pipeline.workflow;
        let decoder = nxrt_metadata::sole_decoder_component(workflow)?;
        nxrt_metadata::decoder_abi(workflow, decoder)?.hidden_output
    });
    anyhow::ensure!(
        authored.as_deref() == Some(hidden),
        "symbolic CUDA hidden output '{hidden}' requires a HiddenStates role on the authored decoder workflow; mark the actual output rather than relying on a sidecar reference"
    );
    Ok(())
}

/// Check declared output roles before permissive inference can replace axes.
pub(in super::super) fn declared_symbolic_cuda_outputs(
    model_path: &std::path::Path,
    limits: &nxrt_loader::OnnxLoadLimits,
    io: &nxrt_metadata::DecoderAbi,
) -> anyhow::Result<DeclaredSymbolicCudaOutputs> {
    if io.logits_indices_input.is_none()
        && io.hidden_output.is_none()
        && io.attention_mask_input.is_none()
    {
        return Ok(Default::default());
    }
    let contracts = crate::graph_port_contracts(model_path, limits)?;
    check_symbolic_cuda_outputs(&contracts, io)
}

pub(in super::super) fn check_symbolic_cuda_outputs(
    contracts: &std::collections::BTreeMap<String, nxrt_metadata::TensorContract>,
    io: &nxrt_metadata::DecoderAbi,
) -> anyhow::Result<DeclaredSymbolicCudaOutputs> {
    use nxrt_metadata::TensorDimension::{Any, Fixed, Symbol};

    let tokens = io.token_input.as_deref().context(
        "symbolic CUDA prefill requires a declared token input; set the decoder token role",
    )?;
    let shape = |name: &str| {
        contracts
            .get(name)
            .map(|port| port.shape.as_slice())
            .with_context(|| format!("symbolic CUDA prefill requires port '{name}'; correct its decoder role or export the missing port"))
    };
    if let Some(mask) = io.attention_mask_input.as_deref() {
        let token_shape = shape(tokens)?;
        let mask_shape = shape(mask)?;
        anyhow::ensure!(
            matches!((token_shape, mask_shape), ([batch, _], [mask_batch, Symbol(total)])
                if !total.is_empty()
                    && (matches!(mask_batch, Fixed(1)) || matches!(batch, Symbol(_)) && batch == mask_batch))
                && contracts[mask].dtype == "int64",
            "symbolic CUDA mask '{mask}' has {:?} {mask_shape:?}; declare INT64 [1, past+query] with an explicit symbolic total axis and the token batch dimension",
            contracts[mask].dtype
        );
    }
    let hidden = io.hidden_output.as_deref().map(|name| {
        let token_shape = shape(tokens)?;
        let output = shape(name)?;
        let width = match (token_shape, output) {
            ([batch, query @ Symbol(_)], [output_batch, rows, Fixed(width)])
                if batch != query && query == rows
                    && (matches!(output_batch, Fixed(1)) || matches!(batch, Symbol(_)) && batch == output_batch)
                    && contracts[name].dtype == "float32" =>
                        usize::try_from(*width).ok().filter(|width| *width > 0),
            _ => None,
        }.with_context(|| format!(
            "symbolic CUDA hidden output '{name}' has {:?} {output:?}; declare FP32 [1, query, features] with the token query symbol from '{tokens}' and a fixed positive feature width",
            contracts[name].dtype
        ))?;
        Ok::<_, anyhow::Error>((name.to_owned(), width))
    }).transpose()?;
    let Some(indices) = io.logits_indices_input.as_deref() else {
        return Ok(DeclaredSymbolicCudaOutputs {
            indexed_logits: None,
            hidden,
        });
    };
    let logits = io.logits_output.as_deref().context(
        "indexed CUDA prefill requires a declared logits output; set the decoder logits role",
    )?;
    let fixed_axes = [
        (tokens, shape(tokens)?.first()),
        (indices, shape(indices)?.first()),
    ];
    let varying_step_axes = io
        .position_ids_input
        .iter()
        .chain(&io.attention_mask_input)
        .map(|name| (name.as_str(), 1));
    let state_axes = io.state_groups.iter().flat_map(|group| {
        group.sequence_axis.into_iter().flat_map(move |axis| {
            group
                .ports
                .iter()
                .flat_map(move |port| [(port.input.as_str(), axis), (port.output.as_str(), axis)])
        })
    });
    for (port, axis) in [(tokens, 1)]
        .into_iter()
        .chain(varying_step_axes)
        .chain(state_axes)
    {
        if let Some(dim @ Symbol(symbol)) = shape(port)?.get(axis)
            && let Some((unit_port, _)) = fixed_axes.iter().find(|(_, unit)| *unit == Some(dim))
        {
            anyhow::bail!(
                "indexed CUDA prefill requires varying axis {axis} of '{port}', but its declared symbol '{symbol}' is shared with unit axis 0 of '{unit_port}'; export separate symbols for query, state and unit axes"
            );
        }
    }
    let logits_shape = shape(logits)?;
    let (width, unit_axes) = logits_shape.split_last().filter(|(_, axes)| matches!(axes.len(), 1 | 2))
        .with_context(|| format!("indexed CUDA logits '{logits}' have declared shape {logits_shape:?}; export [1, vocab] or [1, 1, vocab]"))?;
    let width = match width {
        Fixed(value) => usize::try_from(*value).ok().filter(|value| *value > 0),
        _ => None,
    }.with_context(|| format!("indexed CUDA logits '{logits}' have declared shape {logits_shape:?}; export a fixed positive vocabulary extent independent of the batch and index axes"))?;
    for (axis, dim) in unit_axes.iter().enumerate() {
        anyhow::ensure!(
            matches!(dim, Fixed(1) | Any)
                || matches!(dim, Symbol(_))
                    && fixed_axes.iter().any(|(_, unit)| *unit == Some(dim)),
            "indexed CUDA logits '{logits}' axis {axis} is declared as {dim:?}; declare extent 1 or share the unit axis of '{tokens}' or '{indices}', not a query or state axis"
        );
    }
    let mut expected = vec![nxrt_ir::Dim::Static(1); unit_axes.len()];
    expected.push(nxrt_ir::Dim::Static(width));
    Ok(DeclaredSymbolicCudaOutputs {
        indexed_logits: Some(expected),
        hidden,
    })
}

/// Fill the resolved decode ABI from the ONNX graph's declared ports when the
/// package's sidecar declares no `io` block AND the graph is a hybrid
/// linear-attention decoder (exposes recurrent `conv_state`/`recurrent_state`
/// state pairs).
///
/// Hybrid SSM/attention decoders (qwen3.5/3.6) ship a thin
/// `inference_metadata.yaml` that names only `grouped_query_attention` and no
/// `io` port contract. Without that contract the Resource Governor cannot derive
/// the per-layer KV page byte geometry (only the periodic full-attention layers
/// hold dense KV) and native load fails with `per-layer KV page geometry is
/// unknown`. The graph itself already encodes the exact topology, so this
/// derives the sparse dense `kv_inputs`/`kv_outputs` and the fixed recurrent
/// `state_pairs` directly from the port inventory via
/// `nxrt_model_io::interop::derive_decoder_abi_from_graph`.
///
/// This is deliberately attribute/shape-driven, never model-name-gated, and
/// engages only for the recurrent-hybrid case (the safety gate is a non-empty
/// derived `state_pairs`, mirroring the native decode driver's
/// `derive_fallback_io`). An already-resolved ABI always wins; pure-dense
/// decoders (no state pairs) are left untouched and keep their existing load
/// path. The result is installed as a *derived* ABI rather than written into
/// the deprecated serialized block, so it stays one representation.
pub(in super::super) fn maybe_fill_hybrid_io_from_graph(
    metadata: &mut InferenceMetadata,
    model_path: &Path,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> anyhow::Result<()> {
    // A workflow-recognized or legacy-declared ABI is always authoritative.
    if metadata.decoder_io().is_some() {
        return Ok(());
    }
    let Some(graph_info) = crate::engine::decoder_graph_info_from_model_path(model_path, limits)?
    else {
        return Ok(());
    };
    let Some(io) = nxrt_model_io::interop::derive_decoder_abi_from_graph(&graph_info) else {
        return Ok(());
    };
    metadata.set_derived_decoder_io(io);
    Ok(())
}

pub(super) fn package_selection_from_session_options(
    session_options: &LoadOptions,
    variant: Option<&str>,
) -> onnx_model_package::SelectionRequest {
    let execution_provider = session_options.execution_providers.first().map(|provider| {
        match provider.selection.name.as_str() {
            "cpu" => "CPUExecutionProvider".to_string(),
            "cuda" => "CUDAExecutionProvider".to_string(),
            "coreml" | "core-ml" | "core_ml" => "CoreMLExecutionProvider".to_string(),
            "webgpu" | "web-gpu" | "web_gpu" => "WebGpuExecutionProvider".to_string(),
            "metal" => "MlxExecutionProvider".to_string(),
            name if name.ends_with("ExecutionProvider") => name.to_string(),
            name => format!("{name}ExecutionProvider"),
        }
    });
    onnx_model_package::SelectionRequest {
        variant: variant.map(str::to_owned),
        execution_provider,
        ..Default::default()
    }
}

pub(in super::super) fn load_inference_metadata(
    model_directory: &ModelDirectory,
) -> anyhow::Result<InferenceMetadata> {
    let _span = nxrt_tracer::prof_span!("engine.metadata_load");
    if let Some(metadata_path) = &model_directory.metadata_path {
        return nxrt_metadata::load_metadata(metadata_path)
            .map_err(|e| anyhow::anyhow!("Failed to load metadata: {e}"));
    }
    anyhow::bail!(
        "model package '{}' has no native inference metadata; provide inference_metadata.yaml, .yml or .json declaring the actual pipeline.workflow before loading the Engine",
        model_directory.root.display()
    )
}

/// Admit metadata for the bare-decoder decode path.
///
/// Schema-version conformance is validated directly. A bare decoder may not
/// silently skip a separately declared adapter component or adapter service:
/// either would produce base-model output rather than the package semantics.
/// The extension identity/version comes from the owning typed declaration, not
/// from a second capability list.
pub(super) fn admit_native_adapter_discovery(
    metadata: &InferenceMetadata,
    device: &crate::native_decode::NativeDecodeDevice,
) -> anyhow::Result<Option<Arc<nxrt_metadata::AdapterServiceContract>>> {
    let Some(service) = &metadata.adapters else {
        admit_inference_metadata(metadata)?;
        return Ok(None);
    };
    let nxrt_metadata::AdapterTargetRequest::Discover { component, .. } = &service.targets else {
        admit_inference_metadata(metadata)?;
        unreachable!("explicit bare adapter service is rejected by semantic admission")
    };
    nxrt_metadata::validate_metadata(metadata)
        .map_err(|errors| anyhow::anyhow!("Invalid inference metadata: {errors:?}"))?;
    anyhow::ensure!(
        device == &crate::native_decode::NativeDecodeDevice::Cpu,
        "automatic ordinary adapter discovery requires Native CPU's proved low-rank parameter input capability; select Native CPU or an executor implementing this provider contract"
    );
    let decoder = metadata.pipeline.as_ref().and_then(|pipeline| nxrt_metadata::classify_workflow(&pipeline.workflow).contracted_single_decoder()).context("automatic Native adapter discovery requires exactly one contracted decoder graph; use an admitted composite adapter executor for other topology")?;
    anyhow::ensure!(
        component == decoder,
        "automatic Native adapter component {component:?} is not the admitted ordinary decoder component {decoder:?}; select that exact authored graph or use an adapter-aware composite workflow"
    );
    anyhow::ensure!(
        nxrt_metadata::extensions::ADAPTERS_V1.matches_wire_name(&service.application_capability),
        "Native ordinary adapter executor does not implement required capability {:?}; use the declared capability's executor",
        service.application_capability
    );
    if let Some(pipeline) = &metadata.pipeline {
        for (name, component) in &pipeline.workflow.components {
            anyhow::ensure!(
                !matches!(
                    &component.implementation,
                    nxrt_metadata::ComponentImplementation::Adapter { .. }
                ),
                "ordinary Native adapter discovery cannot skip separately declared adapter component {name:?}; select its admitted workflow executor"
            );
        }
    }
    Ok(Some(Arc::new(service.clone())))
}

pub(in super::super) fn admit_inference_metadata(
    metadata: &InferenceMetadata,
) -> anyhow::Result<()> {
    nxrt_metadata::validate_metadata(metadata)
        .map_err(|errors| anyhow::anyhow!("Invalid inference metadata: {errors:?}"))?;

    let extension = metadata
        .adapters
        .as_ref()
        .map(|service| {
            service.application_capability.split_once('@').map_or_else(
                || service.application_capability.clone(),
                |(identity, version)| format!("{identity}@{version}"),
            )
        })
        .or_else(|| {
            metadata.pipeline.as_ref().and_then(|pipeline| {
                pipeline.workflow.components.values().find_map(|component| {
                    let nxrt_metadata::ComponentImplementation::Adapter { abi, version, .. } =
                        &component.implementation
                    else {
                        return None;
                    };
                    Some(format!("{abi}@{version}"))
                })
            })
        });

    if let Some(extension) = extension {
        anyhow::bail!(
            "the bare decoder cannot execute required semantic extension {extension}; \
             decoding would silently emit base-model output instead of the package semantics. \
             Use the workflow runtime that admits this exact extension."
        );
    }
    Ok(())
}
