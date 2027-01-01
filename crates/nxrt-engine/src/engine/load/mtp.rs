use super::*;

pub(super) fn build_mtp_model_from_resolved(
    mtp_config: ResolvedMtpConfig,
    head_session: MtpHeadModel,
    draft_projection: Option<crate::speculative::DraftProjection>,
    target_initializers: impl FnOnce() -> anyhow::Result<Arc<nxrt_loader::WeightStore>>,
    weight_allocator: F32WeightAllocator,
    native_target: Option<&crate::native_decode::NativeDecodeSession>,
) -> anyhow::Result<MtpModel> {
    let decode_options = nxrt_mobius::proposal::mtp::MtpDecodeOptions {
        kv_mode: mtp_config.public_config.kv_mode,
        batch_size: 1,
        hc_mult: mtp_config.hc_mult,
        hidden_state_rank4: mtp_config.target_hidden_layout == MtpHiddenLayout::Bshc,
        embedding_input: mtp_config.mtp_embedding_input.clone(),
        hidden_input: mtp_config.mtp_hidden_input.clone(),
        hidden_output: mtp_config.mtp_hidden_output.clone(),
        state_output: mtp_config.mtp_state_output.clone(),
    };
    let head_signature = head_session
        .decode_with_config(decode_options, &mtp_config)
        .context("inspect the selected MTP head metadata")?
        .signature()
        .clone();
    if head_signature.hidden_size != mtp_config.public_config.hidden_size {
        anyhow::bail!(
            "MTP head hidden size {} does not match configured target hidden size {}",
            head_signature.hidden_size,
            mtp_config.public_config.hidden_size
        );
    }
    let (embedder, lm_head) = match (&mtp_config.embedding_weights, &mtp_config.lm_head_weights) {
        (MtpWeightSource::File(embedding), MtpWeightSource::File(lm_head)) => (
            MtpEmbedder::Linear(
                LinearEmbedder::from_weights(
                    weight_allocator.read_matrix(
                        embedding,
                        mtp_config.public_config.vocab_size,
                        mtp_config.public_config.hidden_size,
                    )?,
                    mtp_config.public_config.vocab_size,
                    mtp_config.public_config.hidden_size,
                )
                .map_err(|error| anyhow::anyhow!("Invalid MTP embedding weights: {error}"))?,
            ),
            MtpLmHead::Linear(
                LinearLmHead::from_weights(
                    weight_allocator.read_matrix(
                        lm_head,
                        mtp_config.public_config.hidden_size,
                        mtp_config.public_config.vocab_size,
                    )?,
                    mtp_config.public_config.hidden_size,
                    mtp_config.public_config.vocab_size,
                )
                .map_err(|error| anyhow::anyhow!("Invalid MTP LM-head weights: {error}"))?,
            ),
        ),
        (
            MtpWeightSource::TargetInitializer(embedding),
            MtpWeightSource::TargetInitializer(lm_head),
        ) => {
            let (embedder, lm_head, vocab_size) = load_target_initializer_adapters(
                target_initializers()?,
                embedding,
                lm_head,
                mtp_config.public_config.hidden_size,
                draft_projection,
            )?;
            if vocab_size != mtp_config.public_config.vocab_size {
                anyhow::bail!(
                    "MTP target initializer vocabulary {vocab_size} does not match configured vocabulary {}",
                    mtp_config.public_config.vocab_size
                );
            }
            (embedder, lm_head)
        }
        _ => anyhow::bail!(
            "MTP embedding_weights and lm_head_weights must both use files or both use target initializers"
        ),
    };
    let native_portable_binding=head_session.0.portable_artifact_identity().map(|identity|crate::speculative::mtp_execution_identity(&embedder,&lm_head,&mtp_config,identity)).transpose()
            .context("fix complete Native MTP graph/projection/port/cell initialization identity from its actual immutable loaded owners")?;
    let native_owner = MtpModel::prepare_native_owner(
        &head_session,
        &mtp_config,
        &embedder,
        &lm_head,
        native_target,
    )?;
    Ok(MtpModel {
        native_portable_binding,
        native_owner,
        config: mtp_config.public_config.clone(),
        runtime_config: mtp_config.clone(),
        session: head_session,
        #[cfg(test)]
        embedder,
        #[cfg(test)]
        lm_head,
    })
}

/// Resolve an enabled declared head on the selected Native executor, without
/// creating an ORT environment or reference session.
pub(super) struct NativeMtpPackage<'a> {
    pub(super) onnx_load_limits: &'a nxrt_loader::OnnxLoadLimits,
    pub(super) target_initializers: Arc<nxrt_loader::WeightStore>,
    pub(super) mapping_admission:
        Option<Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>>,
    pub(super) directory: &'a ModelDirectory,
    pub(super) graph_weights: &'a crate::keyed_weights::GraphWeightFiles,
    pub(super) portable_files: bool,
    pub(super) file_policy: crate::NativeStateFilePolicy,
    pub(super) target: &'a crate::native_decode::NativeDecodeSession,
}

pub(super) fn resolve_native_mtp_proposer_config(
    metadata: &InferenceMetadata,
    directory: &ModelDirectory,
    config: &EngineConfig,
) -> anyhow::Result<Option<ResolvedMtpConfig>> {
    let explicitly_selected = matches!(&config.speculative_mode, SpeculativeMode::Mtp(_));
    let selected = explicitly_selected
        || (config.auto_enable_mtp
            && config.draft_model.is_none()
            && matches!(&config.speculative_mode, SpeculativeMode::None)
            && metadata
                .speculative
                .as_ref()
                .is_some_and(|contract| contract.distribution_preserving));
    if !selected {
        return Ok(None);
    }
    let contract = metadata.speculative.as_ref().filter(|contract| {
        matches!(
            contract.proposal_execution,
            nxrt_metadata::SpeculativeProposalExecution::RecurrentHead { .. }
        )
    });
    if contract.is_none() {
        anyhow::ensure!(
            !explicitly_selected,
            "MTP was requested but this package declares no canonical MTP proposal contract; declare speculative.proposal_execution.kind: recurrent_head before selecting it"
        );
        return Ok(None);
    }
    let vocab = metadata.model.as_ref().and_then(|model| model.vocab_size).filter(|&value| value > 0).context("selected Native MTP contract needs its actual target vocabulary; declare model.vocab_size")?;
    let resolved = ResolvedMtpConfig::from_canonical_metadata(
        metadata,
        &directory.root,
        vocab,
        config.num_speculative_tokens,
    )?;
    validate_resolved_mtp_config(&resolved)?;
    Ok(Some(resolved))
}

pub(super) fn load_native_mtp_proposer(
    package: NativeMtpPackage<'_>,
    device: &crate::native_decode::NativeDecodeDevice,
    draft_projection: impl FnOnce() -> anyhow::Result<crate::speculative::DraftProjection>,
    resolved: Option<ResolvedMtpConfig>,
) -> anyhow::Result<Option<MtpModel>> {
    let NativeMtpPackage {
        onnx_load_limits,
        target_initializers,
        mapping_admission,
        directory: model_directory,
        graph_weights,
        portable_files,
        file_policy,
        target,
    } = package;
    let Some(resolved) = resolved else {
        return Ok(None);
    };
    resolved.require_native_target_replay(target).context(
        "admit the actual Native target undo/replay authority before loading its MTP participant",
    )?;
    let state_scope = target.semantic_payload_scope()?;
    validate_native_mtp_hidden_output(&model_directory.model_path, &resolved, onnx_load_limits)?;
    let portable_files = if portable_files {
        match file_policy {
            crate::NativeStateFilePolicy::Required => {
                resolved.require_native_state_contract().context(
                    "native_state_files=Required needs the complete loaded MTP state participant",
                )?;
                true
            }
            crate::NativeStateFilePolicy::WhenSupported => {
                resolved.require_native_state_contract().is_ok()
            }
            crate::NativeStateFilePolicy::Disabled => false,
        }
    } else {
        false
    };

    // Resolve managed auxiliary resources only after the metadata has enabled
    // and validated this proposer. Plain Native loads need no auxiliary domain.
    let draft_projection = draft_projection()?;
    // Only an actually enabled independent head opts into managed ordinary
    // buffers. Reuse its real auxiliary authority/process owner; plain Native
    // target loads retain their configured allocation policy.
    let resources = draft_projection.cpu_resources.clone();
    let weight_allocator = F32WeightAllocator::from_cpu_resources(&draft_projection.cpu_resources);
    let head = MtpHeadModel(
        crate::pipeline::NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
            onnx_load_limits,
            component_name: "mtp_head",
            path: &resolved.public_config.head_model,
            package_root: &model_directory.root,
            graph_weights,
            device,
            resources,
            mapping_admission,
            portable_files,
        })
        .context("load the metadata-declared Native MTP head")?,
    );
    {
        let MtpHeadModel(head) = &head;
        head.bind_semantic_payload_scope(state_scope.clone())
            .context("bind the target's actual Host/process scope before preparing the original Native MTP participant")?;
    }
    let model = build_mtp_model_from_resolved(
        resolved,
        head,
        Some(draft_projection),
        || Ok(target_initializers),
        weight_allocator,
        Some(target),
    )?;
    Ok(Some(model))
}

/// Validate the MTP seed port directly from the target graph before execution.
pub(super) fn validate_native_mtp_hidden_output(
    model_path: &Path,
    mtp_config: &ResolvedMtpConfig,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> anyhow::Result<()> {
    let hidden_name = mtp_config.public_config.target_hidden_output.clone();
    use nxrt_model_io::GraphIo as _;
    let graph_io = nxrt_model_io::graph_io_from_model_path_for_names(
        model_path,
        &[],
        std::slice::from_ref(&hidden_name),
        limits,
    )
    .map_err(|error| {
        anyhow::anyhow!("read native MTP target hidden output '{hidden_name}': {error}")
    })?;
    let hidden_output = graph_io
        .outputs()
        .iter()
        .find(|output| output.name == hidden_name)
        .with_context(|| {
            format!("native MTP target model must expose hidden-state output '{hidden_name}'")
        })?;
    if !matches!(
        hidden_output.dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        anyhow::bail!(
            "native MTP target hidden-state output '{hidden_name}' must be Float32, Float16, or BFloat16, got {:?}",
            hidden_output.dtype
        );
    }
    let hidden_size = mtp_config.public_config.hidden_size as i64;
    let matches_layout = match mtp_config.target_hidden_layout {
        MtpHiddenLayout::Bsh => {
            hidden_output.shape.len() == 3
                && hidden_output.shape.last().copied().filter(|dim| *dim > 0) == Some(hidden_size)
        }
        MtpHiddenLayout::Bshc => {
            hidden_output.shape.len() == 4
                && hidden_output.shape[2] == mtp_config.hc_mult as i64
                && hidden_output.shape[3] == hidden_size
        }
    };
    if !matches_layout {
        anyhow::bail!(
            "native MTP target hidden-state output '{hidden_name}' shape {:?} does not match configured {:?} with hc_mult {} and hidden size {}",
            hidden_output.shape,
            mtp_config.target_hidden_layout,
            mtp_config.hc_mult,
            mtp_config.public_config.hidden_size
        );
    }
    Ok(())
}
