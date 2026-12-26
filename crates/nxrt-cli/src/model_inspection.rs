use std::path::Path;

use nxrt_metadata::load_metadata;
use nxrt_model_io::{ModelDirectory, PipelineModelDirectory, discover_model_directories};

use super::resolve_model_dir;

pub(super) fn show(model: &Path) -> anyhow::Result<()> {
    let model_dir = resolve_model_dir(model)?;
    let limits = nxrt_engine::OnnxLoadLimits::default();
    if let Some((assets, _source)) =
        nxrt_model_io::PipelineAssets::discover_managed(&model_dir, &limits)?
    {
        // Archive member names need not exist on the host filesystem.
        let directory = &assets.directory;
        let workflow = &directory.spec.workflow;
        println!("package:         {}", model_dir.display());
        show_components(directory);
        for name in workflow.inputs.keys() {
            println!("input:           {name}");
        }
        for name in workflow.outputs.keys() {
            println!("output:          {name}");
        }
        for group in workflow.slot_groups.keys() {
            println!("state group:     {group}");
        }
        println!("tokenizer:       {}", assets.shared_tokenizer.is_some());
        println!("prompt template: {}", assets.prompt_template.is_some());
        if let Some(metadata) = &directory.metadata {
            show_metadata(metadata);
        }
        return Ok(());
    }
    // Every package declares a workflow, so "declares a workflow" no longer means
    // "is a composed pipeline". Asking the one shared recognizer keeps what this
    // command *prints* consistent with what the engine actually loads — a report
    // that called every decoder a one-component pipeline would be accurate about
    // the metadata and misleading about the model.
    if let Some(directory) =
        PipelineModelDirectory::load_if_declared(&model_dir, &limits)?.filter(|directory| {
            !directory
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.pipeline.as_ref())
                .is_some_and(|pipeline| nxrt_engine::is_single_decoder_workflow(&pipeline.workflow))
        })
    {
        println!("model directory: {}", directory.root.display());
        show_components(&directory);
        match &directory.metadata_path {
            Some(path) => println!("metadata:        {}", path.display()),
            None => println!("metadata:        (none)"),
        }
        if let Some(metadata) = &directory.metadata {
            show_metadata(metadata);
        }
        return Ok(());
    }
    let directory = ModelDirectory::load(&model_dir)?;

    println!("model directory: {}", directory.root.display());
    println!("model file:      {}", directory.model_path.display());
    println!(
        "tokenizer:       {}",
        directory.tokenizer_asset.path.display()
    );
    match &directory.metadata_path {
        Some(path) => println!("metadata:        {}", path.display()),
        None => println!("metadata:        (none)"),
    }
    if let Some(metadata_path) = &directory.metadata_path {
        show_metadata(&load_metadata(metadata_path)?);
    }
    Ok(())
}

fn show_components(directory: &PipelineModelDirectory) {
    println!(
        "pipeline:        {} component(s)",
        directory.model_paths.len()
    );
    for (name, path) in &directory.model_paths {
        // Member paths in an archive are relative to the package root.
        let member = path.strip_prefix(&directory.root).unwrap_or(path);
        println!("  {name}: {}", member.display());
    }
}

fn show_metadata(metadata: &nxrt_metadata::InferenceMetadata) {
    if let Some(model_caps) = &metadata.model {
        if let Some(max_len) = model_caps.max_sequence_length {
            println!("max sequence:    {max_len}");
        }
        if let Some(attention) = &model_caps.attention {
            println!("attention:       {attention:?}");
        }
    }
    if let Some(quantization) = &metadata.quantization {
        println!("quantization:    {quantization:?}");
    }
}

pub(super) fn list(models_dir: &Path) -> anyhow::Result<()> {
    let specs = discover_model_directories(models_dir)?;
    if specs.is_empty() {
        println!("no models found under {}", models_dir.display());
        return Ok(());
    }
    for spec in specs {
        println!("{}\t{}", spec.id, spec.path.display());
    }
    Ok(())
}

pub(super) fn version() {
    println!("nxrt {}", env!("CARGO_PKG_VERSION"));
    let providers = if cfg!(feature = "native-cuda") {
        "cpu, cuda"
    } else {
        "cpu"
    };
    println!("built-in Native execution providers: {providers}");
}
