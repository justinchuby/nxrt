//! Portable directory export. The workflow owns the artifact name.
pub mod program;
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

/// Write a graph and its workflow to a new directory or a .nxrtpackage archive.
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
    ensure!(
        path.file_name() == Some(path.as_os_str())
            && !artifact.contains(['/', '\\', ':'])
            && ModelFormat::discover(path).is_some(),
        "invalid package graph {artifact:?}, use a bare .onnx, .onnx.textproto or .onnx.json filename"
    );
    publish(
        root,
        artifact,
        json,
        [(artifact.as_str(), model)],
        BTreeMap::new(),
        mode,
    )
}

/// Borrow the graphs and assets of a finished assembly. Keep graph construction
/// and source-specific configuration out of the filesystem layer.
pub struct WorkflowPackage<'a> {
    primary: &'a str,
    pub metadata: InferenceMetadata,
    graphs: BTreeMap<&'a str, nxrt_loader::Model<'a>>,
    assets: BTreeMap<&'a str, &'a [u8]>,
}

impl<'a> WorkflowPackage<'a> {
    pub fn from_assembly(
        model: &'a nxrt_mobius::assembly::ModelArtifact<nxrt_loader::WeightStore>,
    ) -> Result<Self> {
        Ok(Self {
            primary: model
                .primary_id()
                .context("workflow publication requires a primary graph")?,
            metadata: model
                .metadata()
                .context("package export requires assembled workflow metadata")?
                .clone(),
            graphs: model
                .components()
                .map(|(id, c)| {
                    (
                        id,
                        nxrt_loader::Model::new(c.component().graph()).with_weights(c.weights()),
                    )
                })
                .collect(),
            assets: model
                .assets()
                .iter()
                .map(|(name, bytes)| (name.as_str(), &bytes[..]))
                .collect(),
        })
    }

    /// Publish a portable workflow archive (.nxrtpackage) or a directory with manifest.
    pub fn write(mut self, root: &Path, format: ModelFormat, mode: WeightExport) -> Result<()> {
        let pipeline = self
            .metadata
            .pipeline
            .as_mut()
            .context("package requires a workflow")?;
        ensure!(
            self.metadata.graph_weights.is_empty(),
            "supply bound graphs without pre-existing graph_weights paths"
        );
        let mut names = BTreeMap::new();
        for (id, component) in pipeline.workflow.components.iter_mut() {
            match &mut component.implementation {
                ComponentImplementation::Binding => continue,
                ComponentImplementation::Onnx { artifact } => {
                    ensure!(
                        self.graphs.contains_key(id.as_str()),
                        "missing graph for workflow component {id:?}"
                    );
                    *artifact = format!("{id}.{}", format.extension());
                    names.insert(id.clone(), artifact.clone());
                }
                _ => {
                    anyhow::bail!("component {id:?} requires an ONNX artifact for portable export")
                }
            }
        }
        ensure!(
            names.len() == self.graphs.len(),
            "provide exactly the ONNX graphs declared by the workflow"
        );
        // Named workflows borrow the root registry on selection. Serializing
        // a second registry makes the package invalid on reload.
        for name in pipeline.additional_workflows.keys() {
            pipeline
                .selected_workflow(Some(name))
                .map_err(anyhow::Error::msg)?;
        }
        let primary = names
            .get(self.primary)
            .with_context(|| format!("missing primary ONNX component {:?}", self.primary))?;
        let json = serde_json::to_string_pretty(&self.metadata)?;
        publish(
            root,
            primary,
            &json,
            names
                .iter()
                .map(|(id, name)| (name.as_str(), &self.graphs[id.as_str()])),
            self.assets,
            mode,
        )
    }
}

fn publish<'a>(
    root: &Path,
    artifact: &str,
    json: &str,
    graphs: impl IntoIterator<Item = (&'a str, &'a nxrt_loader::Model<'a>)>,
    assets: BTreeMap<&str, &[u8]>,
    mode: WeightExport,
) -> Result<()> {
    const METADATA: &str = "inference_metadata.json";
    let manifest = serde_json::json!({
        "schema_version":"1.0",
        "components":{"model":{"component_name":"model","variants":{
            "portable":{"variant_directory":"portable",
                "additional_metadata":{"provider_independent":true},"executor_info":{"nxrt":{
                "model_file":artifact,"inference_metadata":METADATA
            }}}
        }}}
    });
    let graphs: Vec<_> = graphs.into_iter().collect();
    let mut locations = BTreeMap::new();
    if mode == WeightExport::External {
        for (_, model) in &graphs {
            locations.extend(backings(model));
        }
    }
    for (i, name) in locations.values_mut().enumerate() {
        *name = format!("weights-{i}.bin");
    }
    let mut members = std::collections::BTreeSet::new();
    for name in graphs
        .iter()
        .map(|(n, _)| *n)
        .chain(assets.keys().copied())
        .chain(locations.values().map(String::as_str))
        .chain([METADATA])
    {
        ensure!(
            nxrt_metadata::schema::is_package_artifact_path(name)
                && members.insert(name.to_ascii_lowercase()),
            "invalid or duplicate package member {name:?}, use unique package-relative paths"
        );
    }
    for member in &members {
        for (i, _) in member.match_indices('/') {
            ensure!(
                !members.contains(&member[..i]),
                "package file {} conflicts with directory in {member}",
                &member[..i]
            );
        }
    }
    let encode = |name: &str, model: &nxrt_loader::Model<'_>| -> Result<Vec<u8>> {
        let format = ModelFormat::for_path(Path::new(name));
        let bytes = match mode {
            WeightExport::ByName => format.encode_with_weight_keys(model),
            WeightExport::External if locations.is_empty() => {
                format.encode(&nxrt_loader::encode_model_proto(model)?)
            }
            WeightExport::External => format.encode_with_external_data(model, &locations),
        }
        .with_context(|| format!("encode package graph {name}"))?;
        Ok(bytes)
    };
    if nxrt_loader::archive::is_archive_path(root) {
        enum Entry<'a> {
            Graph(&'a nxrt_loader::Model<'a>),
            Bytes(&'a [u8]),
            File(&'a Path),
        }
        let mut sorted = BTreeMap::new();
        sorted.insert(METADATA, Entry::Bytes(json.as_bytes()));
        for (name, model) in graphs {
            sorted.insert(name, Entry::Graph(model));
        }
        for (name, data) in assets {
            sorted.insert(name, Entry::Bytes(data));
        }
        for (source, name) in &locations {
            sorted.insert(name, Entry::File(source));
        }
        return crate::pack::publish(root, |mut writer| {
            for (name, entry) in sorted {
                writer = match entry {
                    Entry::Graph(model) => {
                        let bytes = encode(name, model)?;
                        writer.add_file(name, bytes.len() as u64, bytes.as_slice())?
                    }
                    Entry::Bytes(bytes) => writer.add_file(name, bytes.len() as u64, bytes)?,
                    Entry::File(path) => crate::pack::add_path(writer, name, path)?,
                };
            }
            writer.finish()?;
            Ok(())
        });
    }
    fs::create_dir(root).with_context(|| {
        format!(
            "create new package {}, choose an unused directory under an existing parent",
            root.display()
        )
    })?;
    let dir = root.join("portable");
    fs::create_dir(&dir).with_context(|| format!("create variant {}", dir.display()))?;
    let write = |name: &str, bytes: &[u8]| -> Result<()> {
        let file = dir.join(name);
        let parent = file.parent().context("missing package member directory")?;
        fs::create_dir_all(parent)?;
        ensure!(
            parent.canonicalize()?.starts_with(dir.canonicalize()?),
            "asset path {name} escapes the package"
        );
        fs::File::create_new(file)?.write_all(bytes)?;
        Ok(())
    };
    for (name, model) in graphs {
        let bytes = encode(name, model)?;
        write(name, &bytes).with_context(|| format!("write package graph {name}"))?;
    }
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
    for (name, bytes) in assets {
        write(name, bytes).with_context(|| format!("write package asset {name}"))?;
    }
    write(METADATA, json.as_bytes()).context("write portable/inference_metadata.json")?;
    fs::write(
        root.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )
    .context("write package manifest.json")
}
