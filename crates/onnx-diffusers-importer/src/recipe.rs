use super::*;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub enum Pipeline {
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    FluxPipeline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    Scheduler,
    TextEncoder,
    SecondTextEncoder,
    Tokenizer,
    SecondTokenizer,
    Denoiser,
    Autoencoder,
    SafetyChecker,
    FeatureExtractor,
}

/// Diffusers saves editing workflows under distinct pipeline names.
/// Keep the component family separate from the default request policy.
pub(super) struct EditDefaults {
    pub base: &'static str,
    pub strength: f64,
    pub guidance: Option<f32>,
}

pub(super) fn edit_defaults(class: &str) -> Option<EditDefaults> {
    let (base, strength, guidance) = match class {
        "AnimateDiffVideoToVideoPipeline" => ("AnimateDiffPipeline", 0.8, None),
        "StableDiffusionInpaintPipeline" => ("StableDiffusionPipeline", 1., Some(7.5)),
        "StableDiffusionXLInpaintPipeline" => ("StableDiffusionXLPipeline", 0.9999, Some(7.5)),
        "StableDiffusionImg2ImgPipeline" => ("StableDiffusionPipeline", 0.8, Some(7.5)),
        "StableDiffusionXLImg2ImgPipeline" => ("StableDiffusionXLPipeline", 0.3, Some(5.)),
        "StableDiffusion3Img2ImgPipeline" => ("StableDiffusion3Pipeline", 0.6, Some(7.)),
        // FLUX guidance depends on the checkpoint's guidance embedding.
        "FluxImg2ImgPipeline" => ("FluxPipeline", 0.6, None),
        _ => return None,
    };
    Some(EditDefaults {
        base,
        strength,
        guidance,
    })
}

pub(super) fn base_class(class: &str) -> &str {
    edit_defaults(class).map_or(class, |edit| edit.base)
}

pub(super) fn motion_family(class: &str) -> Option<Pipeline> {
    match base_class(class) {
        "AnimateDiffPipeline" => Some(Pipeline::StableDiffusionPipeline),
        "AnimateDiffSDXLPipeline" => Some(Pipeline::StableDiffusionXLPipeline),
        _ => None,
    }
}

impl Index {
    pub(super) fn inspect(self, root: &Path, limits: Limits) -> Result<Inventory> {
        use Pipeline::*;
        use Role::*;
        let mut components = BTreeMap::new();
        let mut requirements = Vec::new();
        let mut add = |role,
                       folder: &str,
                       declaration: Declaration,
                       library: &str,
                       supported: &[&str]|
         -> Result<()> {
            let class = declared_class(folder, declaration, library, supported)?;
            let component = Component::read(root.join(folder), role, class, limits)?;
            components.insert(role, component);
            Ok(())
        };
        let motion = motion_family(&self.class);
        let pipeline = if let Some(family) = motion {
            // save_pretrained may also serialize the original adapter. The
            // UNetMotionModel already owns all spatial and temporal weights.
            if let Some(adapter) = self.motion_adapter.filter(|pair| pair != &(None, None)) {
                declared_class("motion_adapter", adapter, "diffusers", &["MotionAdapter"])?;
            }
            family
        } else {
            ensure!(
                self.motion_adapter.is_none(),
                "motion_adapter requires an AnimateDiff pipeline"
            );
            serde_json::from_value(Value::String(base_class(&self.class).to_owned()))?
        };
        ensure!(
            matches!(self.image_encoder, None | Some((None, None))),
            "model_index.json: image encoder conditioning is unsupported"
        );
        ensure!(
            self.requires_aesthetics_score.is_none()
                || (pipeline == StableDiffusionXLPipeline
                    && self.requires_aesthetics_score == Some(false)),
            "model_index.json: only SDXL without aesthetic score conditioning is supported"
        );
        let schedulers: &[&str] = match pipeline {
            StableDiffusionPipeline => {
                &["PNDMScheduler", "DDIMScheduler", "EulerDiscreteScheduler"]
            }
            StableDiffusionXLPipeline => &["EulerDiscreteScheduler", "DDIMScheduler"],
            FluxPipeline => &["FlowMatchEulerDiscreteScheduler"],
        };
        add(
            Scheduler,
            "scheduler",
            self.scheduler,
            "diffusers",
            schedulers,
        )?;
        add(
            Autoencoder,
            "vae",
            self.vae,
            "diffusers",
            &["AutoencoderKL"],
        )?;
        add(
            TextEncoder,
            "text_encoder",
            self.text_encoder,
            "transformers",
            &["CLIPTextModel"],
        )?;
        add(
            Tokenizer,
            "tokenizer",
            self.tokenizer,
            "transformers",
            &["CLIPTokenizer"],
        )?;
        let flux = pipeline == FluxPipeline;
        match (self.unet, self.transformer, flux) {
            (Some(u), None, false) => {
                let class = if motion.is_some() {
                    "UNetMotionModel"
                } else {
                    "UNet2DConditionModel"
                };
                add(Denoiser, "unet", u, "diffusers", &[class])?
            }
            (None, Some(t), true) => add(
                Denoiser,
                "transformer",
                t,
                "diffusers",
                &["FluxTransformer2DModel"],
            )?,
            _ => bail!(
                "model_index.json: {pipeline:?} requires exactly one matching denoiser; check unet and transformer"
            ),
        }
        match (pipeline, self.text_encoder_2, self.tokenizer_2) {
            (StableDiffusionPipeline, None, None) => (),
            (StableDiffusionXLPipeline | FluxPipeline, Some(e), Some(t)) => {
                add(
                    SecondTextEncoder,
                    "text_encoder_2",
                    e,
                    "transformers",
                    if flux {
                        &["T5EncoderModel"]
                    } else {
                        &["CLIPTextModelWithProjection"]
                    },
                )?;
                add(
                    SecondTokenizer,
                    "tokenizer_2",
                    t,
                    "transformers",
                    if flux {
                        &["T5TokenizerFast", "T5Tokenizer"]
                    } else {
                        &["CLIPTokenizer"]
                    },
                )?;
            }
            _ => bail!(
                "model_index.json: incompatible second encoder pair for {pipeline:?}; check text_encoder_2 and tokenizer_2"
            ),
        }
        match (self.safety_checker, self.feature_extractor) {
            (None | Some((None, None)), None | Some((None, None))) => {
                ensure!(
                    self.requires_safety_checker != Some(true),
                    "model_index.json requires a safety checker; supply its matching processor and weights"
                );
            }
            (Some(s), Some(f)) if pipeline == StableDiffusionPipeline => {
                add(
                    SafetyChecker,
                    "safety_checker",
                    s,
                    "stable_diffusion",
                    &["StableDiffusionSafetyChecker"],
                )?;
                add(
                    FeatureExtractor,
                    "feature_extractor",
                    f,
                    "transformers",
                    &["CLIPImageProcessor", "CLIPFeatureExtractor"],
                )?;
                requirements.push("execute the declared safety checker and feature extractor before image emission".into());
            }
            _ => bail!(
                "model_index.json: unsupported safety components for {pipeline:?}; supply a matching checker and feature extractor"
            ),
        }
        ensure!(
            pipeline == StableDiffusionXLPipeline
                || (self.force_zeros_for_empty_prompt.is_none() && self.add_watermarker.is_none()),
            "model_index.json: XL prompt or watermark options require StableDiffusionXLPipeline"
        );
        if self.add_watermarker == Some(true) {
            requirements.push("apply the declared image watermark before emission".into());
        }
        let latent_channels = components[&Autoencoder].dimension("latent_channels")?;
        let inpaint = matches!(
            self.class.as_str(),
            "StableDiffusionInpaintPipeline" | "StableDiffusionXLInpaintPipeline"
        );
        let expected = latent_channels
            .checked_mul(if flux {
                4
            } else if inpaint {
                2
            } else {
                1
            })
            .and_then(|c| c.checked_add(u64::from(inpaint)))
            .context("packed latent channels overflow; check vae/config.json")?;
        let denoiser = &components[&Denoiser];
        let input = denoiser.dimension("in_channels")?;
        ensure!(
            input == expected,
            "{}: in_channels {input}, expected {expected} from VAE packing; check latent_channels",
            denoiser.config_path.display()
        );
        if inpaint {
            ensure!(
                denoiser.dimension("out_channels")? == latent_channels,
                "inpainting UNet output must match VAE latent channels"
            );
        }
        let clip = components[&TextEncoder].dimension("hidden_size")?;
        let conditioning_width = match pipeline {
            StableDiffusionPipeline => clip,
            StableDiffusionXLPipeline => clip
                .checked_add(components[&SecondTextEncoder].dimension("hidden_size")?)
                .context("SDXL combined text width overflow; check encoder configs")?,
            FluxPipeline => {
                let pooled = denoiser.dimension("pooled_projection_dim")?;
                ensure!(
                    pooled == clip,
                    "{}: pooled_projection_dim {pooled}, expected CLIP width {clip}; check text_encoder",
                    denoiser.config_path.display()
                );
                components[&SecondTextEncoder].dimension("d_model")?
            }
        };
        let field = if flux {
            "joint_attention_dim"
        } else {
            "cross_attention_dim"
        };
        let width = denoiser.dimension(field)?;
        ensure!(
            width == conditioning_width,
            "{}: {field} {width}, expected {conditioning_width}; check text encoders",
            denoiser.config_path.display()
        );
        Ok(Inventory {
            pipeline,
            diffusers_version: self.version,
            force_zeros_for_empty_prompt: self.force_zeros_for_empty_prompt,
            add_watermarker: self.add_watermarker,
            components,
            inpaint,
            latent_channels,
            conditioning_width,
            requirements,
        })
    }
}

impl Component {
    pub(super) fn read(dir: PathBuf, role: Role, class: String, limits: Limits) -> Result<Self> {
        Self::read_one_of(dir, role, &[&class], limits)
    }

    pub(super) fn read_one_of(
        dir: PathBuf,
        role: Role,
        classes: &[&str],
        limits: Limits,
    ) -> Result<Self> {
        use Role::*;
        ensure!(
            fs::symlink_metadata(&dir).is_ok_and(|m| m.is_dir()),
            "{} must be a local component directory; materialize the snapshot",
            dir.display()
        );
        let filename = match role {
            Scheduler => "scheduler_config.json",
            Tokenizer | SecondTokenizer => "tokenizer_config.json",
            FeatureExtractor => "preprocessor_config.json",
            _ => "config.json",
        };
        let config_path = dir.join(filename);
        let config: Value = if role == Scheduler && classes == [schedule::DPM] {
            schedule::read_midpoint_config(&config_path, limits)?
        } else {
            read_json(&config_path, limits)?
        };
        ensure!(
            config.is_object()
                && config.get("auto_map").is_none()
                && config.get("custom_pipeline").is_none(),
            "{} requires a plain built-in component config without custom code",
            config_path.display()
        );
        let declared = match role {
            Tokenizer | SecondTokenizer => config["tokenizer_class"].as_str(),
            FeatureExtractor => config["image_processor_type"]
                .as_str()
                .or_else(|| config["feature_extractor_type"].as_str()),
            TextEncoder | SecondTextEncoder | SafetyChecker => config["architectures"]
                .as_array()
                .filter(|a| a.len() == 1)
                .and_then(|a| a[0].as_str()),
            _ => config["_class_name"].as_str(),
        };
        let class = classes
            .iter()
            .copied()
            .find(|&class| match (class, declared) {
                ("T5TokenizerFast", Some("T5Tokenizer"))
                | ("CLIPImageProcessor", Some("CLIPFeatureExtractor")) => true,
                _ => declared == Some(class),
            })
            .with_context(|| {
                format!(
                    "{} declares {declared:?}, expected {}; use matching component files",
                    config_path.display(),
                    classes.join(" or ")
                )
            })?;
        Ok(Self {
            class: class.into(),
            config_path,
            config,
        })
    }
}

pub(super) fn declared_class(
    folder: &str,
    declaration: Declaration,
    library: &str,
    supported: &[&str],
) -> Result<String> {
    let (lib, class) = declaration;
    ensure!(
        lib.as_deref() == Some(library) && class.as_deref().is_some_and(|c| supported.contains(&c)),
        "model_index.json: {folder} declares {lib:?}/{class:?}; use {library} with one of {supported:?}"
    );
    let class = class.context("missing component class")?;
    Ok(class)
}
