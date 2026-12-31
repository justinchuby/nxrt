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
    /// PT2 file, GGUF decoder, Transformers checkpoint directory or Diffusers pipeline (model_index.json).
    #[arg(value_name = "SOURCE")]
    archive: PathBuf,
    /// Output .onnx, .onnx.textproto or .onnx.json file.
    #[arg(
        short,
        long,
        required_unless_present_any = ["package_dir", "package"],
        conflicts_with = "package_dir"
    )]
    output: Option<PathBuf>,
    /// Create a new package with manifest, graph(s) and inference metadata.
    #[arg(long, conflicts_with = "metadata_out")]
    package_dir: Option<PathBuf>,
    /// Write an aligned .nxrtpackage archive directly, without staging a directory.
    #[arg(long, conflicts_with_all = ["output", "package_dir", "metadata_out"])]
    package: Option<PathBuf>,
    /// Package graph representation (binary by default, textproto or json).
    #[arg(long, conflicts_with = "output", value_parser = model_format)]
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
    #[command(flatten)]
    diffusion: DiffusionArgs,
}

#[derive(Debug, clap::Args, Default, PartialEq)]
#[command(next_help_heading = "Diffusers pipeline")]
struct DiffusionArgs {
    /// Export RGB editing with default strength in (0, 1] plus latent and source-free generation.
    #[arg(long, conflicts_with = "max_audio_samples")]
    edit_strength: Option<f64>,
    /// Raise the audio sample limit per channel, including the denoiser alignment.
    #[arg(long, conflicts_with = "motion_dir")]
    max_audio_samples: Option<std::num::NonZeroUsize>,
    /// Original ControlNetModel directory paired with an SD base.
    #[arg(long,conflicts_with_all=["motion_dir","frames","max_audio_samples","edit_strength","t5_tokens"])]
    controlnet_dir: Option<PathBuf>,
    /// Diffusers MotionAdapter or complete UNetMotionModel directory for an SD or SDXL base.
    #[arg(long, requires="frames", conflicts_with_all=["t5_tokens","batch"])]
    motion_dir: Option<PathBuf>,
    /// Default frames in the generated clip, within the motion checkpoint's capacity.
    #[arg(long, conflicts_with_all=["batch","max_audio_samples","t5_tokens"], value_parser=clap::value_parser!(u16).range(2..=4096))]
    frames: Option<u16>,
    /// Fixed frame count before temporal VAE decoding for a single text-to-video clip.
    #[arg(long, conflicts_with_all=["frames","batch","motion_dir","controlnet_dir","edit_strength","max_audio_samples"])]
    latent_frames: Option<std::num::NonZeroUsize>,
    /// Height of the latent grid, before VAE decoding. Dynamic defaults use UNet sample_size or 128 for FLUX.
    #[arg(long)]
    latent_height: Option<std::num::NonZeroUsize>,
    /// Width of the latent grid, before VAE decoding. Dynamic defaults use UNet sample_size or 128 for FLUX.
    #[arg(long)]
    latent_width: Option<std::num::NonZeroUsize>,
    /// Default inference steps for the scalar steps request input (default 20).
    #[arg(long)]
    steps: Option<std::num::NonZeroUsize>,
    /// Default image batch size (1). Fixed for profiles without a batch input.
    #[arg(long)]
    batch: Option<std::num::NonZeroUsize>,
    /// Enable guidance and set the default for the request input guidance_scale.
    #[arg(long, allow_negative_numbers = true)]
    guidance_scale: Option<f32>,
    /// Padded text length for Wan or dynamic FLUX (up to 512). Required for fixed FLUX.
    #[arg(long)]
    t5_tokens: Option<std::num::NonZeroUsize>,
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
            package,
            model_format,
            exclude_weights,
            diffusion,
            metadata_out,
            model,
            no_optimize,
            always_metadata,
        } = self;
        if package
            .as_deref()
            .is_some_and(|p| !nxrt_model_io::PipelineAssets::is_archive_path(p))
            || package_dir
                .as_deref()
                .is_some_and(nxrt_model_io::PipelineAssets::is_archive_path)
        {
            return Err("use --package FILE.nxrtpackage for an archive or --package-dir DIR for a directory".into());
        }
        let package_dir = package.or(package_dir);
        let mode = if exclude_weights {
            WeightExport::ByName
        } else {
            WeightExport::External
        };
        let directory = archive.is_dir();
        let is_checkpoint = directory || is_gguf(&archive);
        if is_checkpoint && (model.is_some() || no_optimize) {
            return Err("--model and --no-optimize apply to PT2 archives only".into());
        }
        let is_pipeline = directory
            && archive
                .join("model_index.json")
                .try_exists()
                .map_err(|e| format!("check model_index.json under {}: {e}", archive.display()))?;
        if is_pipeline {
            let dir = package_dir.ok_or("Diffusers pipelines contain multiple graphs, use --package or --package-dir instead of --output")?;
            diffusion
                .export(
                    &archive,
                    &dir,
                    model_format.unwrap_or(ModelFormat::Binary),
                    mode,
                )
                .map_err(|e| format!("import Diffusers pipeline {}: {e:#}", archive.display()))?;
            println!("Wrote ONNX package to {}", dir.display());
            return Ok(());
        }
        if diffusion != DiffusionArgs::default() {
            return Err(
                "Diffusers options require a pipeline directory containing model_index.json".into(),
            );
        }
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
        if is_checkpoint {
            return checkpoint(
                &archive,
                artifact_name
                    .as_deref()
                    .ok_or("use a UTF-8 graph filename")?,
                output,
                package_dir,
                metadata_out,
                always_metadata,
                mode,
            )
            .map_err(|error| format!("{error:#}"));
        }
        if exclude_weights {
            return Err("--exclude-weights requires GGUF, Transformers or Diffusers, PT2 embeds its initializers".into());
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
            nxrt_model_io::program::write(
                &imported.into_product().map_err(|e| e.to_string())?,
                &dir,
                model_format.unwrap_or(ModelFormat::Binary),
                WeightExport::External,
            )
            .map_err(|e| format!("{e:#}"))?;
            println!("Wrote ONNX package to {}", dir.display());
            return Ok(());
        }
        let output = output.ok_or("specify --output, --package or --package-dir")?;
        let published = imported.write_onnx(&output).map_err(|e| e.to_string())?;
        println!("Wrote ONNX model to {}", output.display());
        if let Some(meta_path) = metadata_out
            && let Some(json) = published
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

fn write_sidecar(sidecar: &std::path::Path, json: &str) -> anyhow::Result<()> {
    use anyhow::Context;
    use std::io::Write;
    std::fs::File::create_new(sidecar)
        .with_context(|| {
            format!(
                "choose an unused metadata filename at {}",
                sidecar.display()
            )
        })?
        .write_all(json.as_bytes())?;
    println!("Wrote InferenceMetadata to {}", sidecar.display());
    Ok(())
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
    let budget = mapping_budget();
    let workflow = always || sidecar.is_some() || package.is_some();
    let publish = |product: &nxrt_model_io::program::Product| -> anyhow::Result<()> {
        if let Some(dir) = &package {
            nxrt_model_io::program::write(
                product,
                dir,
                ModelFormat::for_path(std::path::Path::new(name)),
                mode,
            )?;
            println!("Wrote ONNX package to {}", dir.display());
        } else {
            let path = output
                .as_ref()
                .context("choose an ONNX output file or a package")?;
            let json = nxrt_model_io::program::write_loose(product, path, mode)?;
            println!("Wrote ONNX model to {}", path.display());
            if let Some(sidecar) = &sidecar {
                write_sidecar(sidecar, &json)?;
            }
        }
        Ok(())
    };
    let (graph, weights, metadata) = if source.is_dir() {
        use onnx_transformers_importer::ExportTarget;
        let target = if package.is_some() {
            ExportTarget::Package(name)
        } else if workflow {
            ExportTarget::Workflow(name)
        } else {
            ExportTarget::Graph
        };
        let imported = onnx_transformers_importer::import_for_export(source, budget, target)
            .with_context(|| format!("import Transformers checkpoint {}", source.display()))?;
        match imported {
            onnx_transformers_importer::CheckpointExport::Programs(product) => {
                return publish(&product);
            }
            onnx_transformers_importer::CheckpointExport::Single(single) => {
                (single.graph, single.weights, single.metadata)
            }
            onnx_transformers_importer::CheckpointExport::Assembly(model) => {
                let dir = package.context(
                    "multi-component Transformers models require --package or --package-dir",
                )?;
                nxrt_model_io::WorkflowPackage::from_assembly(&model)?.write(
                    &dir,
                    ModelFormat::for_path(std::path::Path::new(name)),
                    mode,
                )?;
                println!("Wrote ONNX package to {}", dir.display());
                return Ok(());
            }
        }
    } else {
        use nxrt_engine::engine::{GgufExport, GgufTarget, import_gguf_decoder};
        let target = if package.is_some() {
            GgufTarget::Package(name)
        } else if workflow {
            GgufTarget::Workflow(name)
        } else {
            GgufTarget::Graph
        };
        match import_gguf_decoder(source, budget, target)
            .with_context(|| format!("import GGUF decoder {}", source.display()))?
        {
            GgufExport::Graph(graph, weights) => (*graph, weights, None),
            GgufExport::Programs(product) => return publish(&product),
        }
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
        let path = output.context("choose --output, --package or --package-dir")?;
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
            write_sidecar(&sidecar, json)?;
        }
    }
    Ok(())
}

fn mapping_budget() -> std::sync::Arc<MappingBudget> {
    std::sync::Arc::new(MappingBudget(std::sync::atomic::AtomicU64::new(1 << 40)))
}

impl DiffusionArgs {
    fn export(
        self,
        source: &std::path::Path,
        dir: &std::path::Path,
        format: ModelFormat,
        mode: WeightExport,
    ) -> anyhow::Result<()> {
        use onnx_diffusers_importer::{NoiseInput, TokenPipelineOptions, import_with_audio_limit};
        let options = TokenPipelineOptions {
            noise: self.edit_strength.map_or(NoiseInput::Supplied, |strength| {
                NoiseInput::ImageEdit { strength }
            }),
            config_limits: Default::default(),
            weight_limits: Default::default(),
            graph_limits: nxrt_mobius::builder::Limits {
                max_nodes: 100_000,
                max_inline_bytes: 64 * 1024 * 1024,
            },
            max_output_pixels: 64 * 1024 * 1024,
            batch: self
                .frames
                .map(usize::from)
                .or_else(|| self.batch.map(Into::into))
                .unwrap_or(1),
            latent_height: self.latent_height.map(Into::into),
            latent_width: self.latent_width.map(Into::into),
            steps: self.steps.map_or(20, Into::into),
            t5_tokens: self.t5_tokens,
            guidance_scale: self.guidance_scale,
        };
        let model = if let Some(frames) = self.latent_frames {
            // The serialized fast UMT5 tokenizer exceeds the CLIP JSON budget.
            let mut options = options;
            options.config_limits.max_config_bytes = 32 << 20;
            onnx_diffusers_importer::import_text_video(
                source,
                frames.get(),
                mapping_budget(),
                options,
            )?
        } else if let Some(control) = self.controlnet_dir {
            onnx_diffusers_importer::import_controlnet(source, &control, mapping_budget(), options)?
        } else if let Some(motion) = self.motion_dir {
            onnx_diffusers_importer::import_animatediff(
                source,
                &motion,
                onnx_diffusers_importer::VideoCompute::Checkpoint,
                mapping_budget(),
                options,
            )?
        } else {
            import_with_audio_limit(
                source,
                mapping_budget(),
                options,
                self.max_audio_samples.map(Into::into),
            )?
        };
        if self.frames.is_some() {
            let pipeline = model.metadata().and_then(|meta| meta.pipeline.as_ref());
            anyhow::ensure!(
                pipeline.is_some_and(|p| p
                    .workflow
                    .outputs
                    .values()
                    .any(|port| port.role == nxrt_metadata::WorkflowOutputRole::Video)),
                "--frames requires a video workflow"
            );
        }
        nxrt_model_io::WorkflowPackage::from_assembly(&model)?.write(dir, format, mode)
    }
}

#[cfg(test)]
mod grid_parity;
