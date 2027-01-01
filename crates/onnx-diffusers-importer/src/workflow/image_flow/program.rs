//! Peer requests share graph definitions and keep all solver state local to the call.
use super::sampling::{Components, bind};
use super::spatial::{Entry, SamplingInputs, choose, optional};
use super::*;
use nxrt_metadata::{
    MetadataError,
    program::{
        Dim, Dtype, Mode, Names, TensorType,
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
                    image: source
                        .zip(edit)
                        .map(|(kind, (_, strength))| {
                            serde_json::Number::from_f64(strength)
                                .context("expected finite strength")
                                .map(|n| spatial::Source::Edit(kind, n))
                        })
                        .transpose()?,
                    grid: if source.is_none() && edit.is_some() {
                        "text_grid"
                    } else {
                        "sampling_grid"
                    },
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

    fn build(&self, body: &mut Body, parts: &Components, entry: &Entry) -> MetaResult<()> {
        let inputs = SamplingInputs::declare(body, entry, self.spatial, self.request_shape)?;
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
        let edit = inputs.edit.clone();
        let draw = labels
            .as_ref()
            .map(|x| bind([("labels", x)]))
            .unwrap_or_default();
        let (noise, schedule) = inputs.schedule(body, parts, entry, draw)?;
        let initial = initialize(body, parts, noise, edit, &schedule)?;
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
        let plan = sampling::Plan {
            initial,
            schedule,
            repeat,
            conditioning,
            scale,
            enabled,
        };
        let state = plan.denoise(
            body,
            parts,
            if self.midpoint {
                sampling::Solver::Midpoint
            } else {
                sampling::Solver::Single
            },
            Names::new(),
            |b, feeds| b.invoke(&parts["transformer"], feeds, ["noise_pred".into()]),
        )?;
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

fn initialize(
    body: &mut Body,
    parts: &Components,
    noise: Handle,
    edit: Option<(EditSource, Handle)>,
    schedule: &Names<Handle>,
) -> MetaResult<Handle> {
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
    Ok(initial)
}
