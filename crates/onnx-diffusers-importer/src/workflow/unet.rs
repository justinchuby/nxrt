//! Spatial UNet programs. Encode conditioning once per request and keep
//! ControlNet residuals local to the current solver evaluation.
use super::*;
use nxrt_metadata::{
    MetadataError,
    program::{
        Dim, Dtype, Input, Mode, Names, Scalar, TensorType,
        builder::{Body, DocumentBuilder, Value as Handle},
        prompts::PromptRows,
        resolve::ResolvedPackage,
    },
};
use nxrt_mobius::models::diffusion::policy::{self, schedule};
use sampling::{Components, bind};
use spatial::{Entry, SamplingInputs};
type MetaResult<T> = Result<T, MetadataError>;

pub(super) struct Recipe {
    pub profile: ImageGeometry,
    pub latent: [usize; 4],
    pub history: bool,
    pub checked: bool,
    pub rows: usize,
    pub residuals: Vec<String>,
    pub assets: Option<Vec<tokenizer::PromptTokenizer>>,
    pub encoder: Option<EditEncoder>,
}
struct Clip {
    seq: usize,
    xl: bool,
    zero_omitted: bool,
    prompt_rows: Dim,
}
enum Source {
    Control {
        image: Handle,
        gain: Handle,
    },
    Inpaint {
        image: Handle,
        mask: Handle,
        strength: Handle,
    },
}
struct Control {
    condition: Handle,
    gain: Handle,
}

impl Recipe {
    pub fn finish(
        mut self,
        root: &Path,
        i: &Inventory,
        o: &TokenPipelineOptions,
        admission: Arc<dyn ExternalMappingAdmission>,
        mut stages: Vec<Stage>,
    ) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
        let assets = self.assets.take();
        let encoder = self.encoder.take();
        let limits = o.graph_limits;
        let xl = i.pipeline == Pipeline::StableDiffusionXLPipeline;
        let (clip, second, seq) = clip_towers(root, admission, limits, xl, self.rows)?;
        let ImageBatch::PromptRows { layout, .. } = self.profile.batch else {
            bail!("a spatial UNet requires a prompt row layout")
        };
        let zero_omitted = xl
            && assets.is_some()
            && o.guidance_scale.is_some()
            && i.force_zeros_for_empty_prompt == Some(true);
        let projection = if let Some(second) = second {
            ensure!(
                seq == second.max_sequence_length,
                "SDXL requires equal CLIP lengths, check both text encoder configurations"
            );
            let width = second
                .projected_width
                .context("SDXL requires a projected second text encoder")?;
            stages.push(Stage {
                name: "clip2",
                graph: second.graph,
                weights: second.weights,
            });
            Some(width)
        } else {
            None
        };
        stages.extend([
            Stage::policy(
                "guidance_rows",
                if zero_omitted {
                    policy::optional_negative_rows(limits, xl)?
                } else {
                    policy::guidance_rows(limits, xl, layout)?
                },
            ),
            Stage::policy(
                "join_text",
                clip_context(i, seq, limits, projection, true, zero_omitted)?,
            ),
            Stage::policy(
                "initialize",
                schedule::initialize(limits, self.latent, false)?,
            ),
        ]);
        if i.inpaint {
            encoder
                .context("inpainting requires a VAE encoder")?
                .register(&mut stages, limits, self.latent)?;
            stages.extend([
                Stage::policy(
                    "inpaint_mask",
                    policy::geometry::inpaint_mask(limits, self.profile.expansion)?,
                ),
                Stage::policy(
                    "add_noise",
                    schedule::initialize(limits, self.latent, true)?,
                ),
            ]);
        }
        let towers = Clip {
            seq,
            xl,
            zero_omitted,
            prompt_rows: if assets.is_some() {
                Dim::Fixed(layout.groups() as u64)
            } else {
                Dim::Symbol("prompt_rows".into())
            },
        };
        let mut doc = DocumentBuilder::new();
        let (mut model, parts) = sampling::register(&mut doc, clip, stages)?;
        doc.default_program("seeded")?;
        let assets = assets.unwrap_or_default();
        for key in ["seeded", "supplied"] {
            let image = if let Some((kind, strength)) = o.noise.edit() {
                spatial::Source::Edit(
                    kind,
                    serde_json::Number::from_f64(strength)
                        .context("expected finite inpainting strength")?,
                )
            } else {
                spatial::Source::Control
            };
            let entry = Entry {
                seeded: key == "seeded",
                image: Some(image),
                grid: "sampling_grid",
                steps: i64::try_from(o.steps)?,
                scale: o
                    .guidance_scale
                    .and_then(|s| serde_json::Number::from_f64(s.into())),
            };
            doc.program(key, |body| self.build(body, &parts, &entry, &towers))?;
            let mut outputs = vec![("rgb_nchw_01", "image")];
            if self.checked {
                outputs.push(("flagged", "flagged"));
            }
            doc.project_all_inputs(key, key, outputs)?;
            for asset in &assets {
                let rows = PromptRows {
                    tokenizer: asset.file.into(),
                    tokens: asset.input.into(),
                    negative_present: (zero_omitted && asset.input == "input_ids")
                        .then(|| "negative_present".into()),
                };
                doc.interface(&format!("{key}_{}", asset.input), rows.interface(key)?)?;
            }
        }
        for asset in assets {
            model = model.asset(asset.file, asset.bytes.into())?;
        }
        Ok(model.finish_program(doc.finish(Default::default())?)?)
    }

    fn build(
        &self,
        b: &mut Body,
        parts: &Components,
        entry: &Entry,
        clip: &Clip,
    ) -> MetaResult<()> {
        let inputs = SamplingInputs::declare(b, entry, self.profile, self.latent)?;
        if self.checked {
            let mut flags = sampling::result(vec![Dim::Symbol("batch_size".into())]);
            flags.dtype = Dtype::Bool;
            b.output("flagged", flags)?;
        }
        let image = inputs
            .edit
            .as_ref()
            .ok_or_else(|| {
                MetadataError::Parse(
                    "missing image binding, declare a control or edit source".into(),
                )
            })?
            .1
            .clone();
        let source = if matches!(entry.image, Some(spatial::Source::Control)) {
            let gain = b.input_spec(
                "control_scale",
                Input {
                    dtype: Dtype::Float32,
                    shape: vec![],
                    default: Some(Scalar::Number(1.into())),
                    present_as: None,
                },
            )?;
            Source::Control { image, gain }
        } else {
            let mask = b.input(
                "mask",
                TensorType {
                    dtype: Dtype::Float32,
                    shape: vec![
                        Dim::Symbol("source_rows".into()),
                        Dim::Fixed(1),
                        Dim::Symbol("source_height".into()),
                        Dim::Symbol("source_width".into()),
                    ],
                },
            )?;
            Source::Inpaint {
                image,
                mask,
                strength: inputs.grid["strength"].clone(),
            }
        };
        let mut ids = Names::new();
        for (port, key) in [("ids", "input_ids"), ("ids_2", "input_ids_2")]
            .into_iter()
            .take(if clip.xl { 2 } else { 1 })
        {
            ids.insert(
                port.into(),
                b.input(
                    key,
                    TensorType {
                        dtype: Dtype::Int64,
                        shape: vec![clip.prompt_rows.clone(), Dim::Fixed(clip.seq as u64)],
                    },
                )?,
            );
        }
        let present = clip
            .zero_omitted
            .then(|| {
                b.input(
                    "negative_present",
                    TensorType {
                        dtype: Dtype::Bool,
                        shape: vec![],
                    },
                )
            })
            .transpose()?;
        let repeat = inputs.repeat.clone();
        let scale = inputs
            .scale
            .as_ref()
            .map(|s| sampling::checked_scale(b, parts, s))
            .transpose()?;
        let (noise, schedule) = inputs.schedule(b, parts, entry, ids.clone())?;
        let (conditioning, enabled) = condition(b, parts, ids, &schedule, scale.as_ref(), present)?;
        let mut prepare = Names::new();
        let mut control = None;
        let initial = match source {
            Source::Control { image, gain } => {
                let features = b.invoke(
                    &parts["control_image_encoder"],
                    bind([("image", &image)]),
                    ["features".into()],
                )?;
                let rows = b.invoke(
                    &parts["control_rows"],
                    bind([
                        ("features", &features["features"]),
                        (
                            "enabled",
                            enabled.as_ref().ok_or_else(|| {
                                MetadataError::Parse(
                                    "control_rows requires enabled, declare a guidance scale"
                                        .into(),
                                )
                            })?,
                        ),
                    ]),
                    ["condition".into()],
                )?;
                control = Some(Control {
                    condition: rows["condition"].clone(),
                    gain,
                });
                pure(b, parts, &noise, &schedule)?
            }
            Source::Inpaint {
                image,
                mask,
                strength,
            } => {
                let rgb = b.invoke(&parts["scale_rgb"], bind([("x", &image)]), ["y".into()])?;
                let masked = b.invoke(
                    &parts["inpaint_mask"],
                    bind([("rgb", &rgb["y"]), ("mask", &mask), ("strength", &strength)]),
                    ["masked_rgb", "latent_mask", "full"].map(String::from),
                )?;
                let latent = encode(b, parts, &masked["masked_rgb"])?;
                prepare = bind([("mask", &masked["latent_mask"]), ("masked", &latent)]);
                let result = b.branch(
                    &masked["full"],
                    |b| Ok(bind([("initial", &pure(b, parts, &noise, &schedule)?)])),
                    |b| {
                        let source = encode(b, parts, &rgb["y"])?;
                        let mixed = b.invoke(
                            &parts["add_noise"],
                            bind([
                                ("source", &source),
                                ("noise", &noise),
                                ("source_gain", &schedule["source_gain"]),
                                ("noise_gain", &schedule["noise_gain"]),
                            ]),
                            ["mixed".into()],
                        )?;
                        Ok(bind([("initial", &mixed["mixed"])]))
                    },
                )?;
                result["initial"].clone()
            }
        };
        let plan = sampling::Plan {
            initial,
            schedule,
            repeat,
            conditioning,
            scale,
            enabled,
        };
        let solver = if self.history {
            sampling::Solver::Multistep
        } else {
            sampling::Solver::Single
        };
        let state = plan.denoise(b, parts, solver, prepare, |b, mut feeds| {
            if let Some(ref control) = control {
                let mut args = feeds.clone();
                args.extend(bind([
                    ("condition", &control.condition),
                    ("scale", &control.gain),
                ]));
                feeds.extend(b.invoke(
                    &parts["controlnet"],
                    args,
                    self.residuals.iter().cloned(),
                )?);
            }
            b.invoke(&parts["unet"], feeds, ["noise_pred".into()])
        })?;
        decode(b, parts, &state, self.checked)
    }
}

fn condition(
    b: &mut Body,
    parts: &Components,
    mut feeds: Names<Handle>,
    schedule: &Names<Handle>,
    scale: Option<&Handle>,
    present: Option<Handle>,
) -> MetaResult<(Names<Handle>, Option<Handle>)> {
    let xl = feeds.contains_key("ids_2");
    feeds.insert("batch".into(), schedule["actual_batch"].clone());
    let mut outputs = vec!["tokens", "attention", "conditioning_rows"];
    if let Some(s) = scale {
        feeds.insert("scale".into(), s.clone());
        outputs.push("enabled");
    }
    if xl {
        feeds.insert("time_ids".into(), schedule["time_ids"].clone());
        outputs.extend(["tokens_2", "geometry"]);
    }
    if let Some(flag) = &present {
        feeds.insert("negative_present".into(), flag.clone());
    }
    let rows = b.invoke(
        &parts["guidance_rows"],
        feeds,
        outputs.into_iter().map(String::from),
    )?;
    let tokens = |key: &str| {
        bind([
            ("input_ids", &rows[key]),
            ("attention_mask", &rows["attention"]),
        ])
    };
    let mut join = bind([("conditioning_rows", &rows["conditioning_rows"])]);
    let mut conditioning = Names::new();
    if xl {
        let a = b.invoke(&parts["clip"], tokens("tokens"), ["hidden_states".into()])?;
        let c = b.invoke(
            &parts["clip2"],
            tokens("tokens_2"),
            ["hidden_states", "text_embeds"].map(String::from),
        )?;
        join.extend(bind([
            ("first", &a["hidden_states"]),
            ("second", &c["hidden_states"]),
            ("projection", &c["text_embeds"]),
        ]));
        if let Some(flag) = present {
            join.extend(bind([
                ("present", &flag),
                ("batch", &schedule["actual_batch"]),
            ]));
        }
        let features = b.invoke(
            &parts["join_text"],
            join,
            ["context", "pooled"].map(String::from),
        )?;
        conditioning.extend(bind([
            ("encoder_hidden_states", &features["context"]),
            ("text_embeds", &features["pooled"]),
            ("time_ids", &rows["geometry"]),
        ]));
    } else {
        let a = b.invoke(
            &parts["clip"],
            tokens("tokens"),
            ["last_hidden_state", "pooler_output"].map(String::from),
        )?;
        join.insert("encoded".into(), a["last_hidden_state"].clone());
        let features = b.invoke(&parts["join_text"], join, ["context".into()])?;
        conditioning.insert("encoder_hidden_states".into(), features["context"].clone());
    }
    Ok((conditioning, rows.get("enabled").cloned()))
}

fn pure(
    b: &mut Body,
    parts: &Components,
    noise: &Handle,
    schedule: &Names<Handle>,
) -> MetaResult<Handle> {
    Ok(b.invoke(
        &parts["initialize"],
        bind([("noise", noise), ("noise_gain", &schedule["sigma"])]),
        ["mixed".into()],
    )?["mixed"]
        .clone())
}
fn encode(b: &mut Body, parts: &Components, rgb: &Handle) -> MetaResult<Handle> {
    let mean = b.invoke(&parts["encoder"], bind([("rgb", rgb)]), ["mean".into()])?;
    Ok(b.invoke(
        &parts["scale_source"],
        bind([("x", &mean["mean"])]),
        ["y".into()],
    )?["y"]
        .clone())
}
fn decode(b: &mut Body, parts: &Components, state: &Handle, checked: bool) -> MetaResult<()> {
    let latent = b.invoke(&parts["normalize"], bind([("x", state)]), ["y".into()])?;
    let raw = b.invoke(
        &parts["vae"],
        bind([("latent", &latent["y"])]),
        ["image".into()],
    )?;
    let rgb = b.invoke(&parts["pixels"], bind([("x", &raw["image"])]), ["y".into()])?;
    let result = if checked {
        let crop = b.invoke(
            &parts["checker_crop"],
            bind([("rgb", &rgb["y"])]),
            ["pixels".into()],
        )?;
        let vision = b.invoke(&parts["checker"], crop, ["pooled".into()])?;
        let checked = b.invoke(
            &parts["checker_decision"],
            bind([("rgb", &rgb["y"]), ("pooled", &vision["pooled"])]),
            ["checked", "flagged"].map(String::from),
        )?;
        b.emit("flagged", &checked["flagged"], Mode::Replace, None)?;
        checked["checked"].clone()
    } else {
        rgb["y"].clone()
    };
    b.emit("image", &result, Mode::Replace, None)
}
