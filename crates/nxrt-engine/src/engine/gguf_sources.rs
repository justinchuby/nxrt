//! Cold complete-source selection. No tensor decoder or runtime family dispatch.
use anyhow::{Context, ensure};
use nxrt_loader::{AdmittedWeightSource, OpenedWeightSource};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_model_io::gguf_source::GgufSourceSelection;
use std::{path::Path, sync::Arc};

/// Validate the complete split set, including a metadata-only member zero,
/// under the same construction limits and cancellation checkpoints.
pub(super) fn index_group<'a>(
    sources: &'a [AdmittedWeightSource],
    selection: &GgufSourceSelection,
    policy: &super::GgufImportPolicy,
    control: &crate::ModelLoadControl,
) -> anyhow::Result<nxrt_loader::AdmittedGgufGroup<'a>> {
    let group = nxrt_loader::AdmittedGgufGroup::from_sources(
        sources,
        policy.max_shards.get(),
        policy.header_bytes.get(),
        || {
            control
                .check(crate::ModelLoadPhase::ResolveModel)
                .map_err(|e| Box::new(e) as nxrt_loader::SourceCheckError)
        },
    )?;
    validate_source_order(selection, &group)?;
    Ok(group)
}

pub(super) fn build_options(
    policy: &super::GgufImportPolicy,
    limits: &nxrt_loader::OnnxLoadLimits,
    sequence_source: nxrt_metadata::SequenceInputKind,
    context_limit: Option<std::num::NonZeroUsize>,
) -> onnx_gguf_importer::BuildOptions {
    onnx_gguf_importer::BuildOptions {
        sequence_source,
        context_limit,
        max_layers: limits.expanded_nodes.get(),
        max_tensors: policy.max_fact_values.get(),
        max_nodes: limits.expanded_nodes.get(),
        max_inline_bytes: policy.graph_bytes.get(),
    }
}

pub(super) fn tokenizer(
    group: &nxrt_loader::AdmittedGgufGroup<'_>,
) -> anyhow::Result<(
    nxrt_model_io::TokenizerAsset,
    nxrt_model_io::PreparedGgufTokenizer,
)> {
    use nxrt_metadata::TokenizerArtifactFormat;
    let source = &group.sources()[group.index().source_order[0]];
    let format = if group
        .index()
        .index
        .metadata
        .contains_key("tokenizer.huggingface.json")
    {
        TokenizerArtifactFormat::GgufHuggingFaceJson
    } else {
        TokenizerArtifactFormat::GgufVocabulary
    };
    let asset = nxrt_model_io::TokenizerAsset {
        path: source.source().path().to_owned(),
        format,
    };
    let prepared = asset.load_from_gguf_source(source)?;
    Ok((asset, prepared))
}

/// Resolve the same embedded sources and exact token spellings for direct
/// execution and portable decoder publication.
pub(super) fn chat(
    group: &nxrt_loader::AdmittedGgufGroup<'_>,
    prepared: &nxrt_model_io::PreparedGgufTokenizer,
) -> anyhow::Result<Option<nxrt_mobius::assembly::program::DecoderChat>> {
    let metadata = &group.index().index.metadata;
    let source = |key: &str| -> anyhow::Result<Option<String>> {
        match metadata.get(key) {
            None => Ok(None),
            Some(nxrt_loader::GgufMetadataValue::String(text)) => Ok(Some((*text).to_owned())),
            Some(value) => anyhow::bail!(
                "GGUF {key} must be STRING, got {value:?}; provide an authored executable Jinja template"
            ),
        }
    };
    let template = source("tokenizer.chat_template")?;
    let tool_template = source("tokenizer.chat_template.tool_use")?;
    let Some(template) = template.or_else(|| tool_template.clone()) else {
        return Ok(None);
    };
    let eos = prepared.primary_eos_token_id.context(
        "GGUF tokenizer.chat_template requires an actual resolved primary EOS id; declare tokenizer.ggml.eos_token_id for embedded JSON instead of guessing among EOG spellings"
    )?;
    let tokenizer = prepared.tokenizer.inner();
    Ok(Some(nxrt_mobius::assembly::program::DecoderChat {
        template,
        tool_template,
        bos_token: prepared
            .facts
            .bos_token_id
            .and_then(|id| tokenizer.id_to_token(id)),
        eos_token: tokenizer.id_to_token(eos),
    }))
}

pub(super) fn validate_vocabulary(
    tokenizer: &nxrt_model_io::Tokenizer,
    product: &nxrt_mobius::models::decoder::BuiltModel,
) -> anyhow::Result<usize> {
    let tokenizer_vocab = tokenizer.inner().get_vocab_size(true);
    let embedding_rows = product.input_vocab;
    let output_rows = product.output_vocab;
    ensure!(
        tokenizer.contiguous_token_id_prefix_len() >= output_rows
            && tokenizer
                .maximum_token_id()
                .is_some_and(|id| u64::from(id) < embedding_rows as u64),
        "GGUF tokenizer inventory has {tokenizer_vocab} entries/{} contiguous output IDs and maximum input ID {:?}, input embeddings have {embedding_rows} rows and logits have {output_rows}; cover every generated output ID and provide embedding rows for all actual tokenizer IDs (sparse input-only IDs are permitted)",
        tokenizer.contiguous_token_id_prefix_len(),
        tokenizer.maximum_token_id()
    );

    Ok(tokenizer_vocab)
}

/// A growing generation history retains every append row independently
/// of whether the execution provider needs an explicit key mask.
pub(super) fn generation_history<'a>(
    module: &onnx_gguf_importer::ResolvedDecoder,
    source: nxrt_metadata::SequenceInputKind,
    mask_input: Option<&'a str>,
) -> nxrt_mobius::models::decoder::AppendHistory<'a> {
    use nxrt_mobius::models::decoder::AppendHistory;
    if source == nxrt_metadata::SequenceInputKind::TokenIds && module.supports_attention_mask() {
        AppendHistory::Full { mask_input }
    } else {
        AppendHistory::AllowLocal
    }
}

/// A source-bound graph or program ready for file export, without a session or runtime rewrites.
pub enum GgufExport {
    Graph(Box<nxrt_ir::Graph>, Arc<nxrt_loader::WeightStore>),
    Programs(Box<nxrt_model_io::program::Product>),
}
pub enum GgufTarget<'a> {
    Graph,
    Workflow(&'a str),
    Package(&'a str),
}

/// Resolve all split members before constructing the shared graph product.
pub fn import_gguf(
    path: &Path,
    mapping: Arc<dyn ExternalMappingAdmission>,
    target: GgufTarget<'_>,
) -> anyhow::Result<GgufExport> {
    let policy = super::GgufImportPolicy::default();
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let selection = GgufSourceSelection::Discover(path.to_owned());
    let control = crate::ModelLoadControl::uncancelled();
    let sources = admit(&selection, &mapping, &policy, &control, "source.gguf")?;
    let group = index_group(&sources, &selection, &policy, &control)?;
    let options = build_options(
        &policy,
        &limits,
        nxrt_metadata::SequenceInputKind::TokenIds,
        None,
    );
    let module = onnx_gguf_importer::resolve(&group, options, None)
        .context("resolve original GGUF semantic roles")?;
    let graph_limits = nxrt_mobius::builder::Limits {
        max_nodes: options.max_nodes,
        max_inline_bytes: options.max_inline_bytes,
    };
    let package = matches!(target, GgufTarget::Package(_));
    // Both frontends must verify the complete admitted group after binding.
    let bind = |graph| -> anyhow::Result<_> {
        let bound = nxrt_loader::bind_graph_keyed_weights(
            graph,
            &group.keyed_files(),
            Some(mapping),
            &limits,
        )?;
        for source in &sources {
            source.verify_unchanged()?;
        }
        Ok(bound)
    };
    if let Some(cfg) = module.decision_config() {
        let (_, t) = tokenizer(&group).context("resolve decision labels and prompt tokenizer")?;
        ensure!(
            t.tokenizer.canonical_serialized_bytes() <= policy.metadata_bytes.get() as u64,
            "decision tokenizer exceeds the metadata byte budget"
        );
        let (mut head, spec) = super::prepared_decision::build_head(
            &module,
            cfg,
            &t.tokenizer,
            graph_limits,
            policy.packed_activation_arithmetic,
        )?;
        let (graph, weights) = bind(head.graph)?;
        return match target {
            GgufTarget::Graph => Ok(GgufExport::Graph(Box::new(graph), weights)),
            GgufTarget::Workflow(name) | GgufTarget::Package(name) => {
                head.graph = graph;
                let assets = if package {
                    Some((spec, serde_json::to_vec(t.tokenizer.inner())?.into()))
                } else {
                    None
                };
                Ok(GgufExport::Programs(Box::new(
                    nxrt_mobius::assembly::program::decision_product(head, weights, name, assets)?,
                )))
            }
        };
    }
    if module.is_non_causal_encoder() && !module.is_masked_diffusion() {
        let mut encoder = module
            .build_encoder(graph_limits)
            .context("build GGUF encoder")?;
        policy
            .packed_activation_arithmetic
            .stamp_model_metadata(&mut encoder.graph);
        let bytes = if package {
            let (_, t) =
                tokenizer(&group).context("embedding package needs the encoder tokenizer")?;
            nxrt_model_io::program::validate_embedding_tokenizer(
                &t.tokenizer,
                encoder.input_vocab,
            )?;
            ensure!(
                t.tokenizer.canonical_serialized_bytes() <= policy.metadata_bytes.get() as u64,
                "encoder tokenizer exceeds the metadata byte budget"
            );
            Some(serde_json::to_vec(t.tokenizer.inner())?.into())
        } else {
            None
        };
        let (graph, weights) = bind(encoder.graph)?;
        return match target {
            GgufTarget::Graph => Ok(GgufExport::Graph(Box::new(graph), weights)),
            GgufTarget::Workflow(name) | GgufTarget::Package(name) => {
                encoder.graph = graph;
                let product =
                    nxrt_mobius::assembly::program::encoder_product(encoder, weights, name, bytes)?;
                Ok(GgufExport::Programs(Box::new(product)))
            }
        };
    }
    let mut decoder = if package {
        ensure!(
            !module.is_non_causal_encoder(),
            "masked diffusion requires its own program, use -o for a bare graph"
        );
        module.build_with_history_and_hybrid_extras(
            options.sequence_source,
            graph_limits,
            None,
            generation_history(&module, options.sequence_source, None),
            None,
            false,
            false,
            Default::default(),
        )
    } else {
        module.build(options.sequence_source, graph_limits)
    }
    .context("build a standalone GGUF decoder for ONNX export")?;
    let assets = if package {
        let (_, t) = tokenizer(&group)
            .context("package generation requires the GGUF tokenizer, use -o for a bare graph")?;
        validate_vocabulary(&t.tokenizer, &decoder)?;
        ensure!(
            t.tokenizer.canonical_serialized_bytes() <= policy.metadata_bytes.get() as u64,
            "tokenizer exceeds the metadata byte budget"
        );
        Some(nxrt_mobius::assembly::program::DecoderAssets {
            chat: chat(&group, &t)?,
            tokenizer: serde_json::to_vec(t.tokenizer.inner())?.into(),
            stop_ids: t.facts.eos_token_id,
            add_special: false,
            parse_special: true,
            sampling: serde_json::json!({"select":"greedy"}),
        })
    } else {
        None
    };
    let (graph, weights) = bind(decoder.graph)?;
    match target {
        GgufTarget::Graph => Ok(GgufExport::Graph(Box::new(graph), weights)),
        GgufTarget::Workflow(name) | GgufTarget::Package(name) => {
            decoder.graph = graph;
            let product =
                nxrt_mobius::assembly::program::decoder_product(decoder, weights, name, assets)?;
            Ok(GgufExport::Programs(Box::new(product)))
        }
    }
}

/// Resolve the container and model-family pairing at ingress. Execution only
/// consumes the graph, decoder ABI and admitted backing files.
pub(crate) fn build_mtp_sidecar(
    group: &nxrt_loader::AdmittedGgufGroup<'_>,
    target_sources: &[AdmittedWeightSource],
    options: onnx_gguf_importer::BuildOptions,
    policy: &super::GgufImportPolicy,
    prefer_fixed_kv: bool,
) -> anyhow::Result<(nxrt_mobius::models::decoder::BuiltModel, usize)> {
    use onnx_gguf_importer::speculative;
    let target_index = target_sources
        .first()
        .map(|source| source.gguf_index())
        .transpose()
        .context("read target GGUF metadata to pair the MTP sidecar")?;
    let paired = speculative::requires_mtp_pair(&group.index().index, target_index.as_deref());
    drop(target_index);
    let target = paired
        .then(|| {
            nxrt_loader::AdmittedGgufGroup::from_sources(
                target_sources,
                policy.max_shards.get(),
                policy.header_bytes.get(),
                || Ok(()),
            )
        })
        .transpose()
        .context("index the complete target GGUF group for MTP pairing")?;
    let (mut built, context) =
        speculative::build_mtp_sidecar(group, target.as_ref(), options, prefer_fixed_kv)?;
    policy
        .packed_activation_arithmetic
        .stamp_model_metadata(&mut built.graph);
    Ok((built, context))
}

fn open(
    path: &Path,
    label: &str,
    mapping: &Arc<dyn ExternalMappingAdmission>,
    control: &crate::ModelLoadControl,
) -> anyhow::Result<AdmittedWeightSource> {
    let path = std::path::absolute(path).context("resolve GGUF member path")?;
    let parent = path
        .parent()
        .context("GGUF member has no parent directory")?;
    let name = path.file_name().context("GGUF member has no filename")?;
    Ok(
        OpenedWeightSource::open_confined(parent, Path::new(name), label)?.admit_and_map(
            mapping.clone(),
            || {
                control
                    .check(crate::ModelLoadPhase::HashSource)
                    .map_err(|e| Box::new(e) as nxrt_loader::SourceCheckError)
            },
        )?,
    )
}
/// Output retains caller order until the group validator resolves canonical split order.
pub(crate) fn admit(
    selection: &GgufSourceSelection,
    mapping: &Arc<dyn ExternalMappingAdmission>,
    policy: &super::GgufImportPolicy,
    control: &crate::ModelLoadControl,
    label: &str,
) -> anyhow::Result<Vec<AdmittedWeightSource>> {
    if let GgufSourceSelection::Exact(files) = selection {
        let explicit = files.members();
        ensure!(
            explicit.len() <= policy.max_shards.get(),
            "explicit GGUF role has {} members above max_shards={}; reduce the role or raise its cold admission limit",
            explicit.len(),
            policy.max_shards
        );
        let mut sources = Vec::with_capacity(explicit.len());
        for (i, path) in explicit.iter().enumerate() {
            let source = open(path, &format!("{label}-{i}.gguf"), mapping, control)?;
            sources.push(source)
        }
        return Ok(sources);
    }
    let GgufSourceSelection::Discover(entry) = selection else {
        unreachable!("Exact handled")
    };
    let source = open(entry, label, mapping, control)?;
    let info = source.gguf_split_info_with_limits(policy.header_bytes.get(), || {
        control
            .check(crate::ModelLoadPhase::ResolveModel)
            .map_err(|e| Box::new(e) as nxrt_loader::SourceCheckError)
    })?;
    let filename = entry.file_name().and_then(|name| name.to_str());
    let named = filename.and_then(nxrt_loader::gguf_split_filename);
    let Some(info) = info else {
        ensure!(
            named.is_none(),
            "GGUF '{}' has a split filename but no matching split header; restore the complete original export or select an actual unsplit source",
            entry.display()
        );
        return Ok(vec![source]);
    };
    let number = info.number;
    let count = info.count;
    if let Some((_, named_number, named_count)) = named {
        ensure!(
            named_number == number && named_count == count,
            "GGUF '{}' canonical filename declares {named_number}/{named_count}, but header declares {number}/{count}; restore the correct original member",
            entry.display()
        );
    }
    ensure!(
        count <= policy.max_shards.get(),
        "GGUF split.no={number}/split.count={count} is invalid or above max_shards={}; provide a complete bounded split set",
        policy.max_shards
    );
    if count == 1 {
        return Ok(vec![source]);
    }
    let absolute = std::path::absolute(entry)?;
    let filename=absolute.file_name().and_then(|s|s.to_str()).context("split GGUF discovery requires a UTF-8 canonical split filename; pass the explicit member role instead")?;
    let suffix = format!("-{:05}-of-{:05}.gguf", number + 1, count);
    let stem=filename.strip_suffix(&suffix).filter(|s|!s.is_empty()).with_context(||format!("GGUF '{}' declares split.no={number}, split.count={count} but lacks matching canonical suffix {suffix:?}; supply an explicit complete member role for renamed files",entry.display()))?;
    let parent = absolute
        .parent()
        .context("split GGUF entry has no containing directory")?;
    let mut original = Some(source);
    let mut sources = Vec::with_capacity(count);
    for i in 0..count {
        if i == number {
            sources.push(original.take().expect("entry used once"))
        } else {
            let path = parent.join(format!("{stem}-{:05}-of-{:05}.gguf", i + 1, count));
            sources.push(open(&path,&format!("{label}-{i}.gguf"),mapping,control).with_context(||format!("open required GGUF split {} of {count} at '{}'; restore the complete sibling set or supply explicit member paths",i+1,path.display()))?)
        }
    }
    Ok(sources)
}

/// Discovery constructs members in canonical filename order. The group's single
/// complete header pass already proves the actual split ordering; do not parse
/// every header again just to derive the same fact.
fn validate_source_order(
    selection: &GgufSourceSelection,
    group: &nxrt_loader::AdmittedGgufGroup<'_>,
) -> anyhow::Result<()> {
    if matches!(selection, GgufSourceSelection::Discover(_)) {
        for (header_number, &filename_number) in group.index().source_order.iter().enumerate() {
            ensure!(
                header_number == filename_number,
                "GGUF member '{}' has header split.no={header_number}, but its canonical filename requires split.no={filename_number}; restore the correctly numbered original member or use an exact role for deliberately renamed files",
                group.sources()[filename_number].source().path().display()
            );
        }
    }
    Ok(())
}
