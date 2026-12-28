//! Single-graph directory export. The workflow owns the artifact name.
use anyhow::{Context, Result, ensure};
pub use nxrt_loader::ModelFormat;
use nxrt_metadata::{ComponentImplementation, InferenceMetadata};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

/// How to supply checkpoint tensors when a model is opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightExport {
    /// Use ordinary relative byte ranges. Packages own independent copies.
    External,
    /// Caller supplies keyed containers at load time.
    ByName,
}

fn backings(model: &nxrt_loader::Model<'_>) -> BTreeMap<PathBuf, String> {
    let mut paths = BTreeMap::new();
    if let Some(weights) = model.weights {
        for weight in model.graph.initializers().values() {
            if let Some((path, _, _)) = weights.external_backing_location(weight) {
                paths.entry(path).or_default();
            }
        }
    }
    paths
}

/// Save a graph next to immutable checkpoint files without embedding their payloads.
pub fn write_external_graph(
    path: &Path,
    model: &nxrt_loader::Model<'_>,
    mode: WeightExport,
) -> Result<()> {
    let format = ModelFormat::for_path(path);
    let bytes = match mode {
        WeightExport::ByName => format.encode_with_weight_keys(model)?,
        WeightExport::External => encode_relative(path, model, format)?,
    };
    fs::File::create_new(path)
        .with_context(|| format!("choose an unused graph filename at {}", path.display()))?
        .write_all(&bytes)?;
    Ok(())
}

fn encode_relative(
    path: &Path,
    model: &nxrt_loader::Model<'_>,
    format: ModelFormat,
) -> Result<Vec<u8>> {
    let mut locations = backings(model);
    let parent = std::path::absolute(path)?
        .parent()
        .context("missing graph parent")?
        .canonicalize()?;
    for (source, name) in &mut locations {
        let relative = source.strip_prefix(&parent).with_context(|| {
            format!(
                "save {} beside the checkpoint or use --package-dir to share its weights",
                path.display()
            )
        })?;
        *name = relative
            .to_str()
            .context("external weight names must be UTF-8")?
            .replace(std::path::MAIN_SEPARATOR, "/");
    }
    Ok(format.encode_with_external_data(model, &locations)?)
}

/// Write a graph and its workflow into a new directory. Publish the manifest last.
/// A package exported by name needs caller-supplied weight containers.
pub fn write_model_package(
    root: &Path,
    model: &nxrt_loader::Model<'_>,
    mode: WeightExport,
) -> Result<()> {
    let json = model
        .metadata
        .metadata_props
        .iter()
        .find(|(key, _)| key == "nxrt.inference_metadata")
        .map(|(_, value)| value)
        .context(
            "package export requires embedded nxrt.inference_metadata with one ONNX component",
        )?;
    let metadata: InferenceMetadata = serde_json::from_str(json)
        .context("decode embedded nxrt.inference_metadata for package export")?;
    let pipeline = metadata
        .pipeline
        .context("package export requires a workflow pipeline")?;
    // Runtime bindings such as token sampling have no graph file.
    let mut components = pipeline
        .workflow
        .components
        .values()
        .filter(|c| !matches!(c.implementation, ComponentImplementation::Binding));
    let Some(ComponentImplementation::Onnx { artifact }) =
        components.next().map(|c| &c.implementation)
    else {
        anyhow::bail!("package export requires one ONNX workflow component");
    };
    ensure!(
        components.next().is_none() && metadata.graph_weights.is_empty(),
        "export one self-contained graph per package without keyed weight declarations"
    );
    let path = Path::new(artifact);
    const METADATA: &str = "inference_metadata.json";
    ensure!(
        path.file_name() == Some(path.as_os_str())
            && !artifact.contains(['/', '\\', ':'])
            && ModelFormat::discover(path).is_some(),
        "invalid package graph {artifact:?}, use a bare .onnx, .onnx.textproto or .onnx.json filename"
    );
    let manifest = serde_json::json!({
        "schema_version":"1.0",
        "components":{"model":{"component_name":"model","variants":{
            "portable":{"variant_directory":"portable","executor_info":{"nxrt":{
                "model_file":artifact,"inference_metadata":METADATA
            }}}
        }}}
    });
    let mut locations = match mode {
        WeightExport::External => backings(model),
        WeightExport::ByName => BTreeMap::new(),
    };
    for (i, name) in locations.values_mut().enumerate() {
        *name = format!("weights-{i}.bin");
    }
    let format = ModelFormat::for_path(path);
    let bytes = if mode == WeightExport::ByName {
        format.encode_with_weight_keys(model)?
    } else if locations.is_empty() {
        format.encode(&nxrt_loader::encode_model_proto(model)?)?
    } else {
        format.encode_with_external_data(model, &locations)?
    };
    fs::create_dir(root).with_context(|| {
        format!(
            "create new package {}, choose an unused directory under an existing parent",
            root.display()
        )
    })?;
    let dir = root.join("portable");
    fs::create_dir(&dir).with_context(|| format!("create variant {}", dir.display()))?;
    for (source, name) in &locations {
        // A fresh destination lets std::fs::copy try fclonefileat on macOS.
        // Other filesystems can fall back to an ordinary independent copy.
        let destination = dir.join(name);
        let expected = source.metadata()?.len();
        let copied = fs::copy(source, &destination).with_context(|| {
            format!(
                "copy {} to {}, check available space or choose --exclude-weights",
                source.display(),
                destination.display()
            )
        })?;
        ensure!(
            copied == expected,
            "incomplete weight copy to {} ({copied} of {expected} bytes), retry with a stable checkpoint",
            destination.display()
        );
    }
    fs::write(dir.join(path), bytes).with_context(|| format!("write package graph {artifact}"))?;
    fs::write(dir.join(METADATA), json).context("write portable/inference_metadata.json")?;
    fs::write(
        root.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )
    .context("write package manifest.json")
}
