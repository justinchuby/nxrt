//! Shared by the unified CLI and the standalone PT2 tool.
use nxrt_model_io::{ModelFormat, WeightExport, write_model_package};
use onnx_torch_importer::{ImportOptions, MetadataPolicy, import_pt2};
use std::path::PathBuf;

fn model_format(value: &str) -> Result<ModelFormat, String> {
    match value {
        "binary" => Ok(ModelFormat::Binary),
        "textproto" => Ok(ModelFormat::TextProto),
        "json" => Ok(ModelFormat::ProtoJson),
        _ => Err(format!(
            "unknown model format {value:?}, choose binary, textproto or json"
        )),
    }
}

#[derive(Debug, clap::Args)]
pub struct ImportArgs {
    /// PT2 archive, .gguf decoder or local Transformers directory with SafeTensors.
    #[arg(value_name = "SOURCE")]
    archive: PathBuf,
    /// Output .onnx, .onnx.textproto or .onnx.json file.
    #[arg(
        short,
        long,
        required_unless_present = "package_dir",
        conflicts_with = "package_dir"
    )]
    output: Option<PathBuf>,
    /// Create a new package with manifest, graph and inference metadata.
    #[arg(long, conflicts_with = "metadata_out")]
    package_dir: Option<PathBuf>,
    /// Package graph representation (binary by default, textproto or json).
    #[arg(long, requires = "package_dir", conflicts_with = "output", value_parser = model_format)]
    model_format: Option<ModelFormat>,
    /// Omit GGUF or SafeTensors weights. Keep inline constants and supply weights by name at load time.
    #[arg(long)]
    exclude_weights: bool,
    /// Optional path to write synthesized `inference_metadata.json`.
    #[arg(long)]
    metadata_out: Option<PathBuf>,
    /// PT2 model name inside a multi-model archive.
    #[arg(long)]
    model: Option<String>,
    /// Disable PT2 graph optimization passes (`ConstantFolding` + `DeadNodeElimination`).
    #[arg(long)]
    no_optimize: bool,
    /// Embed workflow metadata even for a loose decoder or stateless model.
    #[arg(long)]
    always_metadata: bool,
}

impl ImportArgs {
    pub fn convert_pt2(self) -> Result<(), String> {
        if self.archive.is_dir() || is_gguf(&self.archive) {
            return Err("expected a PT2 file, use nxrt import for other sources".into());
        }
        self.run()
    }

    pub(crate) fn run(self) -> Result<(), String> {
        let Self {
            archive,
            output,
            package_dir,
            model_format,
            exclude_weights,
            metadata_out,
            model,
            no_optimize,
            always_metadata,
        } = self;
        let artifact_name = match &output {
            Some(path) => {
                if ModelFormat::discover(path).is_none() {
                    return Err(format!(
                        "invalid output {}, choose .onnx, .onnx.textproto or .onnx.json",
                        path.display()
                    ));
                }
                if let Some(meta) = &metadata_out {
                    let parent = |p: &std::path::Path| {
                        std::path::absolute(p)?
                            .parent()
                            .unwrap_or(p)
                            .canonicalize()
                            .map_err(|e| {
                                std::io::Error::new(
                                    e.kind(),
                                    format!("resolve parent of {}: {e}", p.display()),
                                )
                            })
                    };
                    if parent(path).map_err(|e| e.to_string())?
                        != parent(meta).map_err(|e| e.to_string())?
                        || meta.file_name() == path.file_name()
                    {
                        return Err("choose separate --output and --metadata-out files in the same directory so the relative artifact resolves".into());
                    }
                }
                path.file_name().and_then(|n| n.to_str()).map(str::to_owned)
            }
            None => Some(format!(
                "model.{}",
                model_format.unwrap_or(ModelFormat::Binary).extension()
            )),
        };
        if archive.is_dir() || is_gguf(&archive) {
            if model.is_some() || no_optimize {
                return Err("--model and --no-optimize apply to PT2 archives only".into());
            }
            return checkpoint(
                &archive,
                artifact_name
                    .as_deref()
                    .ok_or("use a UTF-8 graph filename")?,
                output,
                package_dir,
                metadata_out,
                always_metadata,
                if exclude_weights {
                    WeightExport::ByName
                } else {
                    WeightExport::External
                },
            )
            .map_err(|error| format!("{error:#}"));
        }
        if exclude_weights {
            return Err("--exclude-weights requires a GGUF decoder or Transformers directory, PT2 embeds its initializers".into());
        }
        let opts = ImportOptions {
            model_name: model,
            optimize: !no_optimize,
            metadata_policy: if always_metadata || metadata_out.is_some() || package_dir.is_some() {
                MetadataPolicy::Always
            } else {
                MetadataPolicy::Auto
            },
            artifact_name,
            ..ImportOptions::default()
        };
        let imported = import_pt2(&archive, &opts).map_err(|e| e.to_string())?;
        if let Some(dir) = package_dir {
            write_model_package(&dir, &imported.to_onnx_model(), WeightExport::External)
                .map_err(|e| format!("{e:#}"))?;
            println!("Wrote ONNX package to {}", dir.display());
            return Ok(());
        }
        let output = output.ok_or("specify --output or --package-dir")?;
        imported.write_onnx(&output).map_err(|e| e.to_string())?;
        println!("Wrote ONNX model to {}", output.display());
        if let Some(meta_path) = metadata_out
            && let Some(json) = &imported.metadata_json
        {
            std::fs::write(&meta_path, json).map_err(|e| {
                format!("failed to write metadata to '{}': {e}", meta_path.display())
            })?;
            println!("Wrote InferenceMetadata to {}", meta_path.display());
        }
        Ok(())
    }
}

// One admission object per import. Charge all mapped shards for the whole job.
#[derive(Debug)]
struct MappingBudget(std::sync::atomic::AtomicU64);

impl nxrt_memory_api::source_mapping::ExternalMappingAdmission for MappingBudget {
    fn reserve(
        &self,
        path: &std::path::Path,
        bytes: u64,
    ) -> Result<
        Box<dyn nxrt_memory_api::source_mapping::ExternalMappingLease>,
        Box<dyn std::error::Error + Send + Sync>,
    > {
        use std::sync::atomic::Ordering::Relaxed;
        self.0.try_update(Relaxed, Relaxed, |left| left.checked_sub(bytes))
            .map_err(|left| format!(
                "mapping {} requires {bytes} bytes with {left} remaining, choose a smaller checkpoint",
                path.display()
            ))?;
        Ok(Box::new(bytes))
    }
}

fn is_gguf(path: &std::path::Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

fn checkpoint(
    source: &std::path::Path,
    name: &str,
    output: Option<PathBuf>,
    package: Option<PathBuf>,
    sidecar: Option<PathBuf>,
    always: bool,
    mode: WeightExport,
) -> anyhow::Result<()> {
    use anyhow::Context;
    use onnx_transformers_importer::{decoder_export_metadata, import_checkpoint};
    use std::{
        io::Write,
        sync::{Arc, atomic::AtomicU64},
    };
    // A coarse one-TiB ceiling on aggregate mapped file extents, not resident memory.
    let budget = Arc::new(MappingBudget(AtomicU64::new(1 << 40)));
    let workflow = always || sidecar.is_some() || package.is_some();
    let (graph, weights, metadata) = if source.is_dir() {
        let imported = import_checkpoint(source, budget, Default::default())
            .context("import local Transformers decoder")?;
        let metadata = workflow
            .then(|| decoder_export_metadata(source, &imported.model, name))
            .transpose()?;
        (imported.model.graph, imported.weights, metadata)
    } else {
        let imported =
            nxrt_engine::engine::import_gguf_decoder(source, budget, workflow.then_some(name))
                .with_context(|| format!("import GGUF decoder {}", source.display()))?;
        (imported.graph, imported.weights, imported.metadata)
    };
    let mut model = nxrt_loader::Model::new(&graph).with_weights(&weights);
    if let Some(metadata) = metadata {
        model.metadata.metadata_props.push((
            "nxrt.inference_metadata".into(),
            serde_json::to_string_pretty(&metadata)?,
        ));
    }
    if let Some(dir) = package {
        write_model_package(&dir, &model, mode)?;
        println!("Wrote ONNX package to {}", dir.display());
    } else {
        let path = output.context("choose --output or --package-dir")?;
        nxrt_model_io::write_external_graph(&path, &model, mode)?;
        println!("Wrote ONNX model to {}", path.display());
        if let Some(sidecar) = sidecar {
            let json = model
                .metadata
                .metadata_props
                .iter()
                .find(|(key, _)| key == "nxrt.inference_metadata")
                .map(|(_, json)| json)
                .context("missing workflow metadata")?;
            std::fs::File::create_new(&sidecar)
                .with_context(|| {
                    format!(
                        "choose an unused metadata filename at {}",
                        sidecar.display()
                    )
                })?
                .write_all(json.as_bytes())?;
            println!("Wrote InferenceMetadata to {}", sidecar.display());
        }
    }
    Ok(())
}
