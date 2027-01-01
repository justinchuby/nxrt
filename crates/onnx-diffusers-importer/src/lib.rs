//! Inspect an immutable local Diffusers snapshot without loading model weights.
//! Component declarations are data. No Python or custom pipeline code is run.
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

mod recipe;
mod schedule;
mod weights;
pub use recipe::{Pipeline, Role};
pub use schedule::Schedule;
pub use weights::WeightLimits;

/// Bounds each JSON document. The recipe limits the number of documents.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_config_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            // A serialized 49k-token CLIP backend with merge pairs is about 3.5 MiB.
            max_config_bytes: 4 << 20,
        }
    }
}

#[derive(Debug)]
pub struct Component {
    pub class: String,
    pub config_path: PathBuf,
    pub config: Value,
}

/// Configuration inventory only. This does not admit weights or authorize execution.
#[derive(Debug)]
pub struct Inventory {
    pub pipeline: Pipeline,
    pub diffusers_version: Option<String>,
    pub components: BTreeMap<Role, Component>,
    /// The UNet consumes the noisy latent, binary mask and masked source latent.
    pub inpaint: bool,
    pub latent_channels: u64,
    pub conditioning_width: u64,
    pub force_zeros_for_empty_prompt: Option<bool>,
    pub add_watermarker: Option<bool>,
    pub requirements: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    #[serde(rename = "_class_name")]
    class: String,
    motion_adapter: Option<Declaration>,
    #[serde(rename = "_diffusers_version")]
    version: Option<String>,
    #[serde(rename = "_name_or_path")]
    _source: Option<String>,
    scheduler: Declaration,
    vae: Declaration,
    tokenizer: Declaration,
    text_encoder: Declaration,
    tokenizer_2: Option<Declaration>,
    text_encoder_2: Option<Declaration>,
    unet: Option<Declaration>,
    transformer: Option<Declaration>,
    safety_checker: Option<Declaration>,
    feature_extractor: Option<Declaration>,
    requires_safety_checker: Option<bool>,
    requires_aesthetics_score: Option<bool>,
    image_encoder: Option<Declaration>,
    force_zeros_for_empty_prompt: Option<bool>,
    add_watermarker: Option<bool>,
}

type Declaration = (Option<String>, Option<String>);

/// Inspect a caller-owned, immutable directory. Symlinked component directories
/// and files require a materialized snapshot in this profile.
pub fn inspect_diffusers(root: &Path, limits: Limits) -> Result<Inventory> {
    let index: Index = read_json(&root.join("model_index.json"), limits)?;
    index.inspect(root, limits)
}

fn read_bytes(path: &Path, limits: Limits) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path).with_context(|| {
        format!(
            "missing {}; supply a complete local snapshot",
            path.display()
        )
    })?;
    ensure!(
        meta.is_file(),
        "{} must be a regular local file; materialize the snapshot",
        path.display()
    );
    let limit = limits.max_config_bytes as u64;
    ensure!(
        meta.len() <= limit,
        "{} exceeds the {limit} byte configuration limit; check the file or raise max_config_bytes",
        path.display()
    );
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| format!("cannot open {}; check snapshot permissions", path.display()))?
        .take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("cannot read {}; check snapshot permissions", path.display()))?;
    ensure!(
        bytes.len() <= limits.max_config_bytes,
        "{} grew beyond the configuration limit; use an immutable snapshot",
        path.display()
    );
    Ok(bytes)
}
fn read_json<T: serde::de::DeserializeOwned>(path: &Path, limits: Limits) -> Result<T> {
    serde_json::from_slice(&read_bytes(path, limits)?).with_context(|| {
        format!(
            "invalid {}; supply a supported Diffusers configuration",
            path.display()
        )
    })
}

impl Component {
    fn dimension(&self, key: &str) -> Result<u64> {
        self.config[key].as_u64().filter(|n| *n > 0).with_context(|| format!(
            "{}: expected a positive integer for {key}, got {}; check component compatibility",
            self.config_path.display(), self.config[key]))
    }
}

#[cfg(test)]
mod tests;

mod unet;
pub use unet::{
    AudioUnet, DreamLite, Kandinsky3, StableCascade, UnetGraph, VideoCompute, VideoUnet,
};

mod spatial;
pub use spatial::ComponentGraph;
mod vae;
mod video_decoder;
pub use vae::DecoderGraph;
pub use video_decoder::{
    import_cogvideo_decoder, import_hunyuan_video_decoder, import_wan_decoder,
};

mod tokenizer;
mod workflow;
pub use nxrt_mobius::state::PhiloxSeed;
pub use workflow::{
    DiffusersExport, NoiseInput, TokenPipelineOptions, import_ace_step_from_embeddings,
    import_ace_step_from_tokens, import_animatediff, import_conditioned_ace_step,
    import_conditioned_image_flow, import_conditioned_patch, import_conditioned_stable_audio,
    import_controlnet, import_diffusers, import_oobleck_decoder, import_seeded_ace_step,
    import_token_pipeline, import_with_audio_limit,
};
mod flow;
pub use flow::aura::import_auraflow;
pub use flow::chroma::import_chroma;
pub use flow::fibo2::import_fibo2;
pub use flow::joint_video::{
    HunyuanVideo, VideoGeometry, import_hunyuan_image, import_hunyuan_video, import_motif_video,
};
pub use flow::lumina::{
    import_lumina2,
    next::{LuminaNextOptions, import_lumina_next},
};
pub use flow::zimage::import_z_image;
pub use flow::{FlowGeometry, PackedImageModel, flux2::import_flux2, sd3::import_sd3};
mod checker;

mod dance;
pub use dance::{DanceDiffusion, inspect_dance_diffusion};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UnetIndex {
    _class_name: String,
    _diffusers_version: Option<String>,
    scheduler: Declaration,
    unet: Declaration,
}

fn read_unet_pair(
    root: &Path,
    limits: Limits,
    pipeline: &str,
    model: &str,
    solver: &str,
) -> Result<(Component, Component)> {
    let index: UnetIndex = read_json(&root.join("model_index.json"), limits)?;
    let declares = |d: &Declaration, name: &str| {
        d.0.as_deref() == Some("diffusers") && d.1.as_deref() == Some(name)
    };
    ensure!(
        index._class_name == pipeline
            && declares(&index.scheduler, solver)
            && declares(&index.unet, model),
        "model_index.json must declare {pipeline}, {model} and {solver}"
    );
    Ok((
        Component::read(root.join("unet"), Role::Denoiser, model.into(), limits)?,
        Component::read(
            root.join("scheduler"),
            Role::Scheduler,
            solver.into(),
            limits,
        )?,
    ))
}

pub use workflow::pixel::{PixelOptions, import_ddim};

/// Original name of the packed transformer selector.
pub type BriaModel = PackedImageModel;
mod patch;
pub use patch::{
    CogView, CogViewModel, JointClip, JointVideoModel, JoyImage, Kandinsky5, Kandinsky6,
    Kandinsky6Sr, LtxModel, LtxVideo, PatchImageModel, SanaImage, SanaVideo, SanaWorld,
};
mod audio;
pub use audio::ace::import_ace_step;
pub use audio::adaptive::StableAudio3;
pub use audio::import_stable_audio;
pub use audio::longcat::import_longcat_audio;

mod video;
pub use flow::cosmos::Cosmos;
pub use flow::cosmos3::{ActionSequence, Cosmos3};
pub use flow::ernie::import_ernie_image;
pub use flow::hidream::{HiDreamGeometry, import_hidream};
pub use flow::hunyuan_dit::import_hunyuan_dit;
pub use flow::ideogram::{Ideogram, IdeogramOptions, import_ideogram};
pub use flow::krea::import_krea2;
pub use flow::mochi::import_mochi;
pub use flow::nucleus::import_nucleus_image;
pub use flow::omnigen::{OmniReference, import_omnigen};
pub use flow::prior::{PriorOptions, import_prior};
pub use flow::prx::import_prx;
pub use video::VideoDenoiser;
pub use workflow::video::{import_conditioned_video, import_text_video};
