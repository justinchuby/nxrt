//! Peer requests share graph definitions and keep all solver state local to the call.
use super::sampling::{Components, bind};
use super::*;
use nxrt_metadata::{
    MetadataError,
    program::{
        Constant, Dim, Dtype, Input, Mode, Names, Scalar, TensorType,
        builder::{Body, DocumentBuilder, Value as Handle},
    },
};

pub(super) type MetaResult<T> = Result<T, MetadataError>;

pub(super) struct Recipe {
    pub spatial: ImageGeometry,
    pub request_shape: [usize; 4],
    pub midpoint: bool,
    pub text: Option<text::Text>,
    pub states: Names<TensorType>,
}

struct Entry {
    seeded: bool,
    edit: Option<EditSource>,
    grid: &'static str,
    strength: Option<serde_json::Number>,
    steps: i64,
    scale: Option<serde_json::Number>,
}
struct Plan {
    initial: Handle,
    schedule: Names<Handle>,
    repeat: Handle,
    conditioning: Names<Handle>,
    scale: Option<Handle>,
    enabled: Option<Handle>,
}
struct Extent {
    key: &'static str,
    flag: &'static str,
    supplied: Handle,
    present: Handle,
    fallback: Handle,
}
fn optional(body: &mut Body, key: &str, flag: &str) -> MetaResult<(Handle, Handle)> {
    body.optional_input(
        key,
        TensorType {
            dtype: Dtype::Int64,
            shape: vec![],
        },
        flag,
    )
}
fn choose(
    body: &mut Body,
    present: &Handle,
    value: &Handle,
    default: &Handle,
) -> MetaResult<Handle> {
    Ok(body.branch(
        present,
        |_| Ok(bind([("selected", value)])),
        |_| Ok(bind([("selected", default)])),
    )?["selected"]
        .clone())
}
impl Recipe {
    pub fn finish(
        self,
        primary: Stage,
        stages: Vec<Stage>,
        o: &TokenPipelineOptions,
    ) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
        let mut doc = DocumentBuilder::new();
        let (mut model, parts) = sampling::register(&mut doc, primary, stages)?;
        let video = self.spatial.batch.frame_limit().is_some();
        let labels = matches!(self.spatial.batch, ImageBatch::ClassLabels);
        let edit = o.noise.edit();
        let mut modes = vec![("", edit.map(|e| e.0))];
        if let Some((kind, _)) = edit {
            modes.push((
                if video {
                    "text2video_"
                } else if labels {
                    "class2image_"
                } else {
                    "text2image_"
                },
                None,
            ));
            if matches!(kind, EditSource::Rgb) {
                modes.push((
                    if video {
                        "latent2video_"
                    } else {
                        "latent2image_"
                    },
                    Some(EditSource::Latent),
                ));
            }
        }
        doc.default_program("seeded")?;
        for (prefix, source) in modes {
            for name in ["seeded", "supplied"] {
                let entry = format!("{prefix}{name}");
                let request = Entry {
                    seeded: name == "seeded",
                    edit: source,
                    grid: if source.is_none() && edit.is_some() {
                        "text_grid"
                    } else {
                        "sampling_grid"
                    },
                    strength: source
                        .and(edit)
                        .map(|(_, v)| {
                            serde_json::Number::from_f64(v).context("expected finite strength")
                        })
                        .transpose()?,
                    steps: i64::try_from(o.steps)?,
                    scale: o
                        .guidance_scale
                        .map(|v| {
                            serde_json::Number::from_f64(v.into())
                                .context("expected finite guidance")
                        })
                        .transpose()?,
                };
                doc.program(&entry, |body| self.build(body, &parts, &request))?;
                doc.project_all_inputs(
                    &entry,
                    &entry,
                    [(if video { "rgb_tchw_01" } else { "rgb_nchw_01" }, "image")],
                )?;
                if let Some(text) = &self.text {
                    for asset in &text.assets {
                        let binding = nxrt_metadata::program::prompts::PromptRows {
                            tokenizer: asset.file.into(),
                            tokens: asset.input.into(),
                            negative_present: None,
                        };
                        doc.interface(
                            &format!("{entry}_{}", asset.input),
                            binding.interface(&entry)?,
                        )?;
                    }
                }
            }
        }
        if let Some(text) = self.text {
            for asset in text.assets {
                model = model.asset(asset.file, asset.bytes.into())?;
            }
        }
        Ok(model.finish_program(doc.finish(Default::default())?)?)
    }

    fn declare(&self, body: &mut Body, entry: &Entry) -> MetaResult<SamplingInputs> {
        let [batch, channels, h, w] = self.request_shape;
        let frames = self.spatial.batch.frame_limit();
        let dynamic = self.spatial.batch.dynamic();
        let rows = if frames.is_some() {
            Dim::Fixed(1)
        } else if dynamic {
            Dim::Symbol("batch_size".into())
        } else {
            Dim::Fixed(batch as u64)
        };
        let mut shape = vec![
            rows.clone(),
            Dim::Fixed(channels as u64),
            Dim::Symbol("latent_height".into()),
            Dim::Symbol("latent_width".into()),
        ];
        if frames.is_some() {
            shape.insert(2, Dim::Symbol("frames".into()));
        }
        let images = if frames.is_some() {
            Dim::Symbol("decoded_frames".into())
        } else {
            rows
        };
        body.output(
            "image",
            sampling::result(vec![
                images,
                Dim::Fixed(3),
                Dim::Symbol("image_height".into()),
                Dim::Symbol("image_width".into()),
            ]),
        )?;
        let source = sampling::source(body, entry.seeded, &shape)?;
        let (steps, repeat) = sampling::controls(body, entry.steps)?;
        let scale = entry
            .scale
            .as_ref()
            .map(|s| sampling::guidance_input(body, s))
            .transpose()?;
        let mut grid = bind([("steps", &steps)]);
        let mut draw = Names::new();
        let edit = if let Some(kind) = entry.edit {
            let (name, c) = match kind {
                EditSource::Rgb => ("source_image", 3),
                EditSource::Latent => ("source_latent", channels),
            };
            let tensor = body.input(
                name,
                TensorType {
                    dtype: Dtype::Float32,
                    shape: vec![
                        Dim::Symbol("source_rows".into()),
                        Dim::Fixed(c as u64),
                        Dim::Symbol("source_height".into()),
                        Dim::Symbol("source_width".into()),
                    ],
                },
            )?;
            let strength = body.input_spec(
                "strength",
                Input {
                    dtype: Dtype::Float32,
                    shape: vec![],
                    default: entry.strength.clone().map(Scalar::Number),
                    present_as: None,
                },
            )?;
            grid.insert("strength".into(), strength);
            Some((kind, tensor))
        } else {
            None
        };
        let mut axes = vec![
            ("height", "height_present", h * self.spatial.expansion),
            ("width", "width_present", w * self.spatial.expansion),
        ];
        if dynamic {
            axes.push(("batch", "batch_present", frames.unwrap_or(batch)));
        } else {
            draw.insert(
                "batch".into(),
                body.constant(
                    "fixed_batch",
                    Constant {
                        dtype: Dtype::Int64,
                        shape: vec![],
                        fill: Scalar::Number((batch as u64).into()),
                    },
                )?,
            );
        }
        let mut extents = Vec::new();
        for (key, flag, default) in axes {
            let (supplied, present) = optional(body, key, flag)?;
            let fallback = body.constant(
                &format!("default_{key}"),
                Constant {
                    dtype: Dtype::Int64,
                    shape: vec![],
                    fill: Scalar::Number((default as u64).into()),
                },
            )?;
            extents.push(Extent {
                key,
                flag,
                supplied,
                present,
                fallback,
            });
        }
        Ok(SamplingInputs {
            source,
            repeat,
            scale,
            grid,
            draw,
            edit,
            extents,
            dynamic,
        })
    }

    fn build(&self, body: &mut Body, parts: &Components, entry: &Entry) -> MetaResult<()> {
        let inputs = self.declare(body, entry)?;
        let frames = self.spatial.batch.frame_limit();
        let repeat = inputs.repeat.clone();
        let selected = frames
            .map(|_| optional(body, "output_frames", "output_frames_present"))
            .transpose()?;
        let labels = if matches!(self.spatial.batch, ImageBatch::ClassLabels) {
            Some(body.input(
                "class_labels",
                TensorType {
                    dtype: Dtype::Int64,
                    shape: vec![Dim::Symbol("labels".into())],
                },
            )?)
        } else {
            None
        };
        let mut conditioning = Names::new();
        for (key, ty) in &self.states {
            conditioning.insert(key.clone(), body.input(key, ty.clone())?);
        }
        let text = self.text.as_ref().map(|t| t.inputs(body)).transpose()?;
        let scale = inputs
            .scale
            .as_ref()
            .map(|s| sampling::checked_scale(body, parts, s))
            .transpose()?;
        let (initial, schedule) = inputs.initialize(body, parts, entry, labels.as_ref())?;
        let subset = if let Some((count, present)) = selected {
            let total = &schedule["actual_batch"];
            let count = choose(body, &present, &count, total)?;
            Some(body.invoke(
                &parts["frame_selection"],
                bind([("frames", total), ("count", &count), ("present", &present)]),
                ["selected", "iterations", "subset"].map(String::from),
            )?)
        } else {
            None
        };
        let enabled = if let (Some(labels), Some(scale)) = (labels, &scale) {
            let group = body.invoke(
                &parts["label_groups"],
                bind([
                    ("labels", &labels),
                    ("batch", &schedule["actual_batch"]),
                    ("scale", scale),
                ]),
                ["enabled".into(), "active".into()],
            )?;
            conditioning.insert("class_labels".into(), group["active"].clone());
            Some(group["enabled"].clone())
        } else if let (Some(t), Some(args), Some(scale)) = (&self.text, text, &scale) {
            let (enabled, features) =
                t.condition(body, parts, args, scale, &schedule["actual_batch"])?;
            conditioning.extend(features);
            Some(enabled)
        } else {
            None
        };
        if let Some(positions) = parts.get("patch_positions") {
            let mut keys = vec!["positions".into()];
            if frames.is_some() {
                keys.push("temporal_positions".into());
            }
            conditioning.extend(body.invoke(positions, bind([("latent", &initial)]), keys)?);
        }
        let plan = Plan {
            initial,
            schedule,
            repeat,
            conditioning,
            scale,
            enabled,
        };
        let state = plan.denoise(body, parts, self.midpoint)?;
        let source = if let Some(selection) = subset {
            let result = body.branch(
                &selection["subset"],
                |b| {
                    b.invoke(
                        &parts["latent_frames"],
                        bind([("latent", &state), ("selected", &selection["selected"])]),
                        ["frames".into()],
                    )
                },
                |_| Ok(bind([("frames", &state)])),
            )?;
            result["frames"].clone()
        } else {
            state
        };
        let x = body.invoke(&parts["normalize"], bind([("x", &source)]), ["y".into()])?;
        let raw = body.invoke(&parts["vae"], bind([("latent", &x["y"])]), ["image".into()])?;
        let rgb = body.invoke(&parts["pixels"], bind([("x", &raw["image"])]), ["y".into()])?;
        body.emit("image", &rgb["y"], Mode::Replace, None)
    }
}

impl Plan {
    fn denoise(&self, body: &mut Body, parts: &Components, midpoint: bool) -> MetaResult<Handle> {
        let mut init = bind([("state", &self.initial)]);
        if midpoint {
            init.insert("previous".into(), self.initial.clone());
        }
        let result = body.repeat_indexed(
            &self.schedule["evaluations"],
            &self.repeat,
            init,
            |b, carry, i| {
                let index = b.invoke(&parts["index"], bind([("iteration", i)]), ["step".into()])?;
                let args = bind([
                    ("state", &carry["state"]),
                    ("step", &index["step"]),
                    ("schedule", &self.schedule["rows"]),
                ]);
                let predict = |b: &mut Body, scale: Option<&Handle>| -> MetaResult<Names<Handle>> {
                    let prepare = if scale.is_none() && self.enabled.is_some() {
                        "prepare_positive"
                    } else {
                        "prepare"
                    };
                    let mut feeds = self.conditioning.clone();
                    feeds.extend(b.invoke(
                        &parts[prepare],
                        args.clone(),
                        ["sample".into(), "timestep".into()],
                    )?);
                    let p = b.invoke(&parts["transformer"], feeds, ["noise_pred".into()])?;
                    if let Some(gain) = scale {
                        b.invoke(
                            &parts["guidance"],
                            bind([("prediction", &p["noise_pred"]), ("guidance_scale", gain)]),
                            ["estimate".into()],
                        )
                    } else {
                        Ok(bind([("estimate", &p["noise_pred"])]))
                    }
                };
                let p = if let Some(enabled) = &self.enabled {
                    b.branch(
                        enabled,
                        |b| predict(b, self.scale.as_ref()),
                        |b| predict(b, None),
                    )?
                } else {
                    predict(b, self.scale.as_ref())?
                };
                let mut inputs = args;
                if midpoint {
                    inputs.extend(bind([
                        ("prediction", &p["estimate"]),
                        ("previous", &carry["previous"]),
                    ]));
                    let y =
                        b.invoke(&parts["solver"], inputs, ["next".into(), "current".into()])?;
                    Ok(bind([("state", &y["next"]), ("previous", &y["current"])]))
                } else {
                    inputs.extend(p);
                    let y = b.invoke(&parts["solver"], inputs, ["next_state".into()])?;
                    Ok(bind([("state", &y["next_state"])]))
                }
            },
        )?;
        Ok(result["state"].clone())
    }
}

struct SamplingInputs {
    source: Handle,
    repeat: Handle,
    scale: Option<Handle>,
    grid: Names<Handle>,
    draw: Names<Handle>,
    edit: Option<(EditSource, Handle)>,
    extents: Vec<Extent>,
    dynamic: bool,
}

impl SamplingInputs {
    fn initialize(
        self,
        body: &mut Body,
        parts: &Components,
        entry: &Entry,
        labels: Option<&Handle>,
    ) -> MetaResult<(Handle, Names<Handle>)> {
        let Self {
            source,
            repeat,
            mut grid,
            mut draw,
            edit,
            extents,
            dynamic,
            ..
        } = self;
        for axis in extents {
            let value = choose(body, &axis.present, &axis.supplied, &axis.fallback)?;
            grid.insert(axis.key.into(), value);
            grid.insert(axis.flag.into(), axis.present);
        }
        if let Some((kind, tensor)) = &edit {
            let geometry = match kind {
                EditSource::Rgb => "source_geometry",
                EditSource::Latent => "latent_geometry",
            };
            let mut inputs = bind([("source", tensor)]);
            for key in [
                "batch",
                "height",
                "width",
                "batch_present",
                "height_present",
                "width_present",
            ] {
                inputs.insert(key.into(), grid[key].clone());
            }
            let resolved = body.invoke(
                &parts[geometry],
                inputs,
                ["resolved_batch", "resolved_height", "resolved_width"].map(String::from),
            )?;
            for key in ["batch", "height", "width"] {
                grid.insert(key.into(), resolved[&format!("resolved_{key}")].clone());
                grid.insert(format!("{key}_present"), repeat.clone());
            }
        }
        let noise = if entry.seeded {
            for key in ["batch", "height", "width"] {
                if let Some(v) = grid.get(key) {
                    draw.insert(key.into(), v.clone());
                }
            }
            if let Some(labels) = labels {
                draw.extend(bind([
                    ("batch_present", &grid["batch_present"]),
                    ("labels", labels),
                ]));
            }
            draw.insert("seed".into(), source);
            body.invoke(&parts["draw_noise"], draw, ["samples".into()])?["samples"].clone()
        } else {
            source
        };
        grid.insert("latent".into(), noise.clone());
        let mut outputs = vec!["rows", "evaluations", "sigma", "source_gain", "noise_gain"];
        if dynamic {
            outputs.push("actual_batch");
        }
        let schedule = body.invoke(
            &parts[entry.grid],
            grid,
            outputs.into_iter().map(String::from),
        )?;
        let initial = if let Some((kind, tensor)) = edit {
            let latent = match kind {
                EditSource::Latent => tensor,
                EditSource::Rgb => {
                    let normalized =
                        body.invoke(&parts["scale_rgb"], bind([("x", &tensor)]), ["y".into()])?;
                    let posterior = body.invoke(
                        &parts["encoder"],
                        bind([("rgb", &normalized["y"])]),
                        ["mean".into()],
                    )?;
                    body.invoke(
                        &parts["scale_source"],
                        bind([("x", &posterior["mean"])]),
                        ["y".into()],
                    )?["y"]
                        .clone()
                }
            };
            body.invoke(
                &parts["add_noise"],
                bind([
                    ("source", &latent),
                    ("noise", &noise),
                    ("source_gain", &schedule["source_gain"]),
                    ("noise_gain", &schedule["noise_gain"]),
                ]),
                ["mixed".into()],
            )?["mixed"]
                .clone()
        } else {
            noise
        };
        Ok((initial, schedule))
    }
}
