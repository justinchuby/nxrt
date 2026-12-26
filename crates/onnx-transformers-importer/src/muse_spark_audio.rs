use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        clip::{NormKind, NormWeights},
        patch_audio_encoder::{PatchAudioBlock, PatchAudioEncoder, PatchAudioStage},
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("muse_spark_audio")
    .with_explicit_component("import_muse_spark_audio_checkpoint");
pub(crate) const PARENT: FamilyRegistration = FamilyRegistration::new("muse_spark")
    .with_explicit_component("import_muse_spark_audio_checkpoint");

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    patch_sizes: Vec<usize>,
    hidden_sizes: Vec<usize>,
    depths: Vec<usize>,
    num_hidden_layers: usize,
    mlp_ratio: f64,
    conv_kernel_size: usize,
    hidden_act: String,
    rms_norm_eps: f32,
    out_hidden_size: usize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_hidden_states: Option<bool>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: None,
            patch_sizes: vec![16, 6, 5, 4],
            hidden_sizes: vec![256, 512, 1024, 2048],
            depths: vec![2; 4],
            num_hidden_layers: 4,
            mlp_ratio: 4.0,
            conv_kernel_size: 7,
            hidden_act: "gelu".into(),
            rms_norm_eps: 1e-6,
            out_hidden_size: 8192,
            dtype: None,
            torch_dtype: None,
            output_hidden_states: None,
            _initializer_range: None,
            _transformers_version: None,
            _name_or_path: None,
        }
    }
}

struct Stage {
    patch: NonZeroUsize,
    width: NonZeroUsize,
    patch_width: usize,
    inner: usize,
    depth: usize,
}
struct Geometry {
    stages: Vec<Stage>,
    kernel: NonZeroUsize,
    samples_per_token: usize,
    activation: Activation,
}

#[derive(Deserialize)]
struct ParentConfig {
    architectures: Option<Vec<String>>,
    audio_config: Config,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

impl Config {
    fn geometry(&self) -> Result<Geometry> {
        let c = self;
        ensure!(
            c.model_type == "muse_spark_audio"
                && c.architectures
                    .as_deref()
                    .is_none_or(|a| matches!(a, [name] if name == "MuseSparkAudioModel")),
            "Muse Spark audio requires standalone MuseSparkAudioModel, got {:?} {:?}",
            c.model_type,
            c.architectures
        );
        ensure!(
            c.output_hidden_states != Some(true),
            "Muse Spark waveform tower returns final states only; disable output_hidden_states"
        );
        let count = c.num_hidden_layers;
        ensure!(
            (1..=64).contains(&count)
                && [c.patch_sizes.len(), c.hidden_sizes.len(), c.depths.len()]
                    .into_iter()
                    .all(|n| n == count),
            "Muse Spark audio patch_sizes, hidden_sizes and depths must each have num_hidden_layers={count} entries in 1-64 stages"
        );
        ensure!(
            c.out_hidden_size > 0
                && i64::try_from(c.out_hidden_size).is_ok()
                && c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.0,
            "Muse Spark audio requires positive representable out_hidden_size and finite positive rms_norm_eps"
        );
        let kernel = NonZeroUsize::new(c.conv_kernel_size)
            .filter(|n| i64::try_from(n.get()).is_ok())
            .context("Muse Spark audio conv_kernel_size must be positive and fit Int64")?;
        let activation = match c.hidden_act.as_str() {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "relu" => Activation::Relu,
            "silu" => Activation::Silu,
            name => anyhow::bail!("Muse Spark audio hidden_act={name:?} is unsupported"),
        };
        let mut samples_per_token = 1usize;
        let mut input = 1usize;
        let mut stages = Vec::with_capacity(count);
        let mut blocks = 0usize;
        for (i, ((patch, width), depth)) in c
            .patch_sizes
            .iter()
            .zip(&c.hidden_sizes)
            .zip(&c.depths)
            .enumerate()
        {
            let patch = NonZeroUsize::new(*patch)
                .with_context(|| format!("Muse Spark audio patch_sizes[{i}] must be positive"))?;
            let width = NonZeroUsize::new(*width)
                .filter(|n| i64::try_from(n.get()).is_ok())
                .with_context(|| {
                    format!("Muse Spark audio hidden_sizes[{i}] must be positive and fit Int64")
                })?;
            let patch_width = input
                .checked_mul(patch.get())
                .filter(|&n| i64::try_from(n).is_ok())
                .context("Muse Spark audio flattened patch width exceeds Int64")?;
            samples_per_token = samples_per_token
                .checked_mul(patch.get())
                .filter(|&n| i64::try_from(n).is_ok())
                .context("Muse Spark audio samples-per-token overflows Int64")?;
            let inner = c.mlp_ratio * width.get() as f64;
            ensure!(
                inner.is_finite()
                    && (1.0..i64::MAX as f64).contains(&inner)
                    && inner < usize::MAX as f64,
                "Muse Spark audio mlp_ratio={} produces invalid intermediate size at stage {i}",
                c.mlp_ratio
            );
            blocks = blocks
                .checked_add(*depth)
                .filter(|&n| n <= 512)
                .context("Muse Spark audio depths must total at most 512 conv blocks")?;
            stages.push(Stage {
                patch,
                width,
                patch_width,
                inner: inner as usize,
                depth: *depth,
            });
            input = width.get();
        }
        Ok(Geometry {
            stages,
            kernel,
            samples_per_token,
            activation,
        })
    }
}

fn rms(r: &mut Roles<'_>, stem: &str, width: usize) -> Result<NormWeights> {
    Ok(NormWeights {
        scale: r.take(&format!("{stem}.weight"), &[width])?,
        bias: None,
        kind: NormKind::RmsNorm,
    })
}

fn bind(
    c: Config,
    g: Geometry,
    source: &AdmittedSafeTensors,
    parent: bool,
    dtype: Option<DataType>,
) -> Result<PatchAudioEncoder> {
    const FIRST: &str = "layers.0.patch_embedder.proj.weight";
    let prefix = if parent {
        let mut prefixes = ["model.audio_tower.", "audio_tower."]
            .into_iter()
            .filter(|prefix| {
                let first = format!("{prefix}{FIRST}");
                source.tensors().any(|(name, _)| name == first)
            });
        let (Some(prefix), None) = (prefixes.next(), prefixes.next()) else {
            anyhow::bail!(
                "Muse Spark parent needs exactly one original model.audio_tower.{FIRST} or audio_tower.{FIRST}; restore an unambiguous checkpoint"
            );
        };
        prefix
    } else {
        ""
    };
    let path = |role: &str| format!("{prefix}{role}");
    let mut r = Roles::new(source, &path(FIRST), dtype)?;
    r.source.retain(|name, _| name.starts_with(prefix));
    ensure!(
        r.source.len() <= 16_384,
        "Muse Spark waveform tower exceeds the 16384-tensor limit; supply the original tower"
    );
    ensure!(
        matches!(r.dtype, DataType::Float32 | DataType::BFloat16),
        "Muse Spark audio supports original Float32 or BFloat16 tensors, got {:?}; do not retype checkpoint tensors",
        r.dtype
    );
    let mut stages = Vec::with_capacity(g.stages.len());
    for (i, s) in g.stages.into_iter().enumerate() {
        let key = |role: &str| path(&format!("layers.{i}.{role}"));
        let width = s.width.get();
        let mut blocks = Vec::with_capacity(s.depth);
        for j in 0..s.depth {
            let key = |role: &str| path(&format!("layers.{i}.conv_blocks.{j}.{role}"));
            blocks.push(PatchAudioBlock {
                conv: r.take(&key("conv.weight"), &[width, 1, g.kernel.get()])?,
                conv_bias: r.take(&key("conv.bias"), &[width])?,
                norm: rms(&mut r, &key("norm"), width)?,
                up: r.linear(&key("mlp.fc1"), s.inner, width, true)?,
                down: r.linear(&key("mlp.fc2"), width, s.inner, true)?,
            });
        }
        stages.push(PatchAudioStage {
            patch: s.patch,
            width: s.width,
            projection: r.linear(&key("patch_embedder.proj"), width, s.patch_width, true)?,
            norm: rms(&mut r, &key("patch_embedder.norm"), width)?,
            blocks,
        });
    }
    let width = stages
        .last()
        .context("missing Muse Spark audio stage")?
        .width
        .get();
    let norm = rms(&mut r, &path("norm"), width)?;
    let projection = r.linear(&path("proj"), c.out_hidden_size, width, true)?;
    let output_norm = rms(&mut r, &path("post_proj_norm"), c.out_hidden_size)?;
    ensure!(
        r.source.is_empty(),
        "unexpected Muse Spark audio tensor {:?}; restore the waveform tower's original weights",
        r.source.keys().next()
    );
    Ok(PatchAudioEncoder {
        stages,
        kernel: g.kernel,
        dtype: r.dtype,
        activation: g.activation,
        epsilon: c.rms_norm_eps,
        norm,
        projection,
        output_norm,
        tensors: r.bindings,
    })
}

pub struct ImportedMuseSparkAudio {
    pub artifact: ComponentArtifact,
    pub weights: Arc<WeightStore>,
    pub samples_per_token: usize,
    pub dtype: DataType,
}

/// Encode preprocessed mono waveforms in the retained checkpoint dtype. Streaming chunks must contain a
/// nonzero whole multiple of `samples_per_token`. Use the artifact's typed
/// histories for streaming. Seed each opaque history field with zeros at
/// the requested batch size. A stateless export pads its own beginning.
pub fn import_muse_spark_audio_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    streaming: bool,
) -> Result<ImportedMuseSparkAudio> {
    ensure!(
        options.context_limit.is_none(),
        "Muse Spark audio does not take a language context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let (c, parent, parent_dtype) = match identity.model_type.as_str() {
        "muse_spark_audio" => (
            serde_json::from_slice(&bytes)
                .context("read the original Muse Spark waveform-tower config")?,
            false,
            None,
        ),
        "muse_spark" => {
            let p: ParentConfig = serde_json::from_slice(&bytes)
                .context("read original Muse Spark audio_config from the parent checkpoint")?;
            ensure!(p.architectures.as_deref().is_none_or(|names| matches!(names, [name] if name == "MuseSparkModel" || name == "MuseSparkForConditionalGeneration")),
                "unsupported Muse Spark parent architectures {:?}; supply an original Muse Spark checkpoint", p.architectures);
            (
                p.audio_config,
                true,
                declared_dtype(p.dtype.as_deref(), p.torch_dtype.as_deref())?,
            )
        }
        other => anyhow::bail!(
            "Muse Spark waveform import requires model_type=muse_spark_audio or muse_spark, got {other:?}; supply the original config"
        ),
    };
    let g = c.geometry()?;
    let samples_per_token = g.samples_per_token;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let declaration =
        declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?.or(parent_dtype);
    let encoder = bind(c, g, &source, parent, declaration)?;
    let dtype = encoder.dtype;
    let artifact = encoder
        .build(streaming, options.graph_limits)
        .context("build the Muse Spark waveform tower; check the patch and convolution geometry")?;
    let (artifact, weights) = bind_component("muse_spark_audio", artifact, &source, admission)?;
    Ok(ImportedMuseSparkAudio {
        artifact,
        weights,
        samples_per_token,
        dtype,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_chunk_alignment_and_preserves_input_channels_in_each_patch() {
        let c = Config {
            model_type: "muse_spark_audio".into(),
            ..Config::default()
        };
        let g = c.geometry().unwrap();
        assert_eq!(g.samples_per_token, 1920);
        assert_eq!(g.stages[1].patch_width, 256 * 6);
    }

    #[test]
    fn rejects_stage_lists_that_disagree_with_configured_depth() {
        let c = Config {
            model_type: "muse_spark_audio".into(),
            depths: vec![1],
            ..Config::default()
        };
        assert!(c.geometry().err().unwrap().to_string().contains("depths"));
    }
}
