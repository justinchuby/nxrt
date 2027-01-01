//! Resolve source geometry before drawing noise or checking a supplied tensor.
use super::*;
use nxrt_metadata::{
    MetadataError,
    program::{
        Constant, Dim, Dtype, Input, Names, Scalar, TensorType,
        builder::{Body, Value as Handle},
    },
};
use sampling::{Components, bind};
type MetaResult<T> = Result<T, MetadataError>;
pub(super) enum Source {
    Control,
    Edit(EditSource, serde_json::Number),
}
pub(super) struct Entry {
    pub seeded: bool,
    pub image: Option<Source>,
    pub grid: &'static str,
    pub steps: i64,
    pub scale: Option<serde_json::Number>,
}
struct Extent {
    key: &'static str,
    flag: &'static str,
    supplied: Handle,
    present: Handle,
    fallback: Handle,
}
pub(super) fn optional(body: &mut Body, key: &str, flag: &str) -> MetaResult<(Handle, Handle)> {
    body.optional_input(
        key,
        TensorType {
            dtype: Dtype::Int64,
            shape: vec![],
        },
        flag,
    )
}
pub(super) fn choose(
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
pub(super) struct SamplingInputs {
    time_ids: bool,
    source: Handle,
    pub repeat: Handle,
    pub scale: Option<Handle>,
    pub grid: Names<Handle>,
    draw: Names<Handle>,
    pub edit: Option<(EditSource, Handle)>,
    extents: Vec<Extent>,
    dynamic: bool,
}

impl SamplingInputs {
    pub fn declare(
        body: &mut Body,
        entry: &Entry,
        spatial: ImageGeometry,
        request_shape: [usize; 4],
    ) -> MetaResult<SamplingInputs> {
        let [batch, channels, h, w] = request_shape;
        let frames = spatial.batch.frame_limit();
        let dynamic = spatial.batch.dynamic();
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
        let edit = if let Some(image) = &entry.image {
            let (kind, name, c) = match image {
                Source::Control => (EditSource::Rgb, "control_image", 3),
                Source::Edit(EditSource::Rgb, _) => (EditSource::Rgb, "source_image", 3),
                Source::Edit(EditSource::Latent, _) => {
                    (EditSource::Latent, "source_latent", channels)
                }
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
            if let Source::Edit(_, default) = image {
                let strength = body.input_spec(
                    "strength",
                    Input {
                        dtype: Dtype::Float32,
                        shape: vec![],
                        default: Some(Scalar::Number(default.clone())),
                        present_as: None,
                    },
                )?;
                grid.insert("strength".into(), strength);
            }
            Some((kind, tensor))
        } else {
            None
        };
        let mut axes = vec![
            ("height", "height_present", h * spatial.expansion),
            ("width", "width_present", w * spatial.expansion),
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
            time_ids: spatial.time_id_rows.is_some(),
        })
    }

    pub fn schedule(
        self,
        body: &mut Body,
        parts: &Components,
        entry: &Entry,
        extra: Names<Handle>,
    ) -> MetaResult<(Handle, Names<Handle>)> {
        let Self {
            source,
            repeat,
            mut grid,
            mut draw,
            edit,
            extents,
            dynamic,
            time_ids,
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
            if !extra.is_empty() {
                draw.insert("batch_present".into(), grid["batch_present"].clone());
                draw.extend(extra);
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
        if time_ids {
            outputs.push("time_ids");
        }
        let schedule = body.invoke(
            &parts[entry.grid],
            grid,
            outputs.into_iter().map(String::from),
        )?;
        Ok((noise, schedule))
    }
}

pub(super) enum Task {
    TextImage,
    ClassImage,
    TextVideo,
    Inpaint,
    Control,
}

/// Editing packages expose generation peers over the same component registry.
/// Inpainting and control require their source on every invocation.
pub(super) fn entries(o: &TokenPipelineOptions, task: Task) -> Result<Vec<(String, Entry)>> {
    let edit = o.noise.edit();
    let mut modes = vec![("", edit.map(|e| e.0))];
    let generation = match task {
        Task::TextImage => Some("text2image_"),
        Task::ClassImage => Some("class2image_"),
        Task::TextVideo => Some("text2video_"),
        Task::Control | Task::Inpaint => None,
    };
    if let (Some((kind, _)), Some(name)) = (edit, generation) {
        modes.push((name, None));
        if matches!(kind, EditSource::Rgb) {
            modes.push((
                if matches!(task, Task::TextVideo) {
                    "latent2video_"
                } else {
                    "latent2image_"
                },
                Some(EditSource::Latent),
            ));
        }
    }
    let mut entries = Vec::new();
    for (prefix, source) in modes {
        for name in ["seeded", "supplied"] {
            let entry = format!("{prefix}{name}");
            let request = Entry {
                seeded: name == "seeded",
                image: if matches!(task, Task::Control) {
                    Some(Source::Control)
                } else {
                    source
                        .zip(edit)
                        .map(|(kind, (_, strength))| {
                            serde_json::Number::from_f64(strength)
                                .context("expected finite strength")
                                .map(|n| Source::Edit(kind, n))
                        })
                        .transpose()?
                },
                grid: if source.is_none() && edit.is_some() {
                    "text_grid"
                } else {
                    "sampling_grid"
                },
                steps: i64::try_from(o.steps)?,
                scale: o
                    .guidance_scale
                    .map(|v| {
                        serde_json::Number::from_f64(v.into()).context("expected finite guidance")
                    })
                    .transpose()?,
            };
            entries.push((entry, request));
        }
    }
    Ok(entries)
}
pub(super) fn initialize(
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
