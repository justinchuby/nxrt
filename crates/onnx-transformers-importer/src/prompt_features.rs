use super::*;

pub struct ImportedPromptFeatures {
    pub graph: nxrt_ir::Graph,
    pub weights: Arc<WeightStore>,
    pub vocab_size: usize,
}

/// Import the bare Qwen3 trunk and an auxiliary lookup on its input table.
pub fn import_qwen3_prompt_features(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedPromptFeatures> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg: config::Config =
        serde_json::from_slice(&bytes).context("read Qwen3Model configuration")?;
    let geometry = cfg.qwen3_features()?;
    let dtype = cfg.declared_dtype()?;
    let vocab_size = cfg.vocab_size;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let definition = definition_in_namespace(cfg, geometry, dtype, &source, "", "")?;
    let module = dense_module(definition, options.graph_limits)?;
    let task = dense::CausalLMTask {
        options: TaskOptions {
            context_limit: options.context_limit,
            ..Default::default()
        },
    };
    let graph = task.build_prompt_features(&module, options.graph_limits)?;
    let (artifact, weights) = bind_component(
        "prompt_features",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedPromptFeatures {
        graph: artifact.into_parts().0,
        weights,
        vocab_size,
    })
}
