//! Waveform and latent audio sampling workflows.
use super::sampling::{self, Sampling, bind};
use super::*;
use nxrt_metadata::program::{
    Dim, Mode, audio::Audio, builder::DocumentBuilder, resolve::ResolvedPackage,
};

fn wav(channels: usize, rate: usize) -> Result<Audio> {
    Ok(Audio {
        output: "audio".into(),
        container: nxrt_metadata::MediaContainer::Wav,
        encoding: nxrt_metadata::MediaEncoding::PcmS16Le,
        channels: u16::try_from(channels)?.try_into()?,
        sample_rate_hz: u32::try_from(rate)?.try_into()?,
        source_sample_rate_hz: None,
        delivery: nxrt_metadata::MediaDelivery::Buffered,
        prevent_clipping: false,
    })
}
fn waveform_shape(channels: usize, axis: &str) -> Vec<Dim> {
    vec![
        Dim::Fixed(1),
        Dim::Fixed(channels as u64),
        Dim::Symbol(axis.into()),
    ]
}

mod ace;
pub use ace::{
    import_ace_step_from_embeddings, import_ace_step_from_tokens, import_conditioned_ace_step,
    import_seeded_ace_step,
};
mod text;
use nxrt_mobius::models::diffusion::policy::{geometry::WaveGeometry, ipndm};
pub(super) use text::import_text_audio;

impl DanceDiffusion {
    /// One configured clip per invocation. Supply a UINT64 seed or FP32 normal noise [1,channels,samples].
    pub fn import_pipeline(
        &self,
        count: usize,
        weights: WeightLimits,
        limits: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
        self.import_with_sample_limit(count, self.sample_size(), weights, limits, admission)
    }

    /// The limit bounds generated samples per channel, including the aligned tail.
    pub fn import_with_sample_limit(
        &self,
        count: usize,
        max_samples: usize,
        weights: WeightLimits,
        limits: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
        ensure!(
            max_samples >= self.sample_size() && max_samples.is_multiple_of(self.alignment()),
            "audio limit must cover the checkpoint default {} and be a multiple of {}",
            self.sample_size(),
            self.alignment()
        );
        let profile = WaveGeometry::new(self.channels(), self.alignment(), max_samples)?;
        ensure!(
            (1..=ipndm::MAX_STEPS).contains(&count),
            "IPNDM requires 1 to {} steps, got {count}",
            ipndm::MAX_STEPS
        );
        let stages = [
            sampling::index_stage(limits)?,
            Stage::policy("draw_noise", profile.draw(limits)?),
            Stage::policy(
                "sampling_grid",
                ipndm::grid_with_geometry(limits, Some(profile))?,
            ),
            Stage::policy("coordinate", ipndm::coordinate(limits)?),
            Stage::policy("update", ipndm::waveform_update(self.channels(), limits)?),
            Stage::policy("clip_audio", profile.finish(limits)?),
        ];
        let unet = Stage::learned("unet", self.build_unet(weights, limits, admission, true)?)?;
        let mut doc = DocumentBuilder::new();
        let (model, parts) = sampling::register(&mut doc, unet, stages)?;
        let audio = wav(self.channels(), self.sample_rate())?;
        let axes = [(
            "audio_samples",
            "samples_present",
            i64::try_from(self.sample_size())?,
        )];
        let steps = i64::try_from(count)?;
        let wave = waveform_shape(self.channels(), "padded_samples");
        doc.default_program("seeded")?;
        for entry in ["seeded", "supplied"] {
            doc.program(entry, |body| {
                body.output(
                    "audio",
                    sampling::result(waveform_shape(self.channels(), "output_samples")),
                )?;
                let Sampling {
                    initial,
                    mut grid,
                    repeat,
                } = sampling::inputs(body, &parts["draw_noise"], entry, steps, &wave, &axes)?;
                grid.insert("wave".into(), initial.clone());
                let schedule = body.invoke(
                    &parts["sampling_grid"],
                    grid,
                    ["rows", "evaluations", "output_samples"].map(String::from),
                )?;
                let history =
                    bind(["wave", "previous", "older", "oldest"].map(|key| (key, &initial)));
                let final_state = body.repeat_indexed(
                    &schedule["evaluations"],
                    &repeat,
                    history,
                    |body, carry, index| {
                        let step = body.invoke(
                            &parts["index"],
                            bind([("iteration", index)]),
                            ["step".into()],
                        )?;
                        let step = &step["step"];
                        let coordinate = body.invoke(
                            &parts["coordinate"],
                            bind([("schedule", &schedule["rows"]), ("step", step)]),
                            ["time".into(), "row".into()],
                        )?;
                        let estimate = body.invoke(
                            &parts["unet"],
                            bind([("sample", &carry["wave"]), ("time", &coordinate["time"])]),
                            ["prediction".into()],
                        )?;
                        let mut inputs = carry.clone();
                        inputs.extend(bind([
                            ("step", step),
                            ("row", &coordinate["row"]),
                            ("prediction", &estimate["prediction"]),
                        ]));
                        let updated = body.invoke(
                            &parts["update"],
                            inputs,
                            ["next".into(), "current".into()],
                        )?;
                        Ok(bind([
                            ("wave", &updated["next"]),
                            ("previous", &updated["current"]),
                            ("older", &carry["previous"]),
                            ("oldest", &carry["older"]),
                        ]))
                    },
                )?;
                let clip = body.invoke(
                    &parts["clip_audio"],
                    bind([
                        ("raw", &final_state["wave"]),
                        ("audio_samples", &schedule["output_samples"]),
                    ]),
                    ["audio".into()],
                )?;
                body.emit("audio", &clip["audio"], Mode::Replace, None)
            })?;
            doc.interface(entry, audio.interface(entry)?)?;
        }
        Ok(model.finish_program(doc.finish(Default::default())?)?)
    }
}

/// Package an AutoencoderOobleck decoder as a variable-length latent-to-WAV workflow.
pub fn import_oobleck_decoder(
    dir: &Path,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
    let decoder = crate::audio::oobleck::decode(dir, config, weights, limits, admission)?;
    let stage = Stage::learned("vae", decoder.component)?;
    let (mut inputs, _) = nxrt_mobius::assembly::program::tensor_ports(&stage.graph, stage.name)?;
    let latent = inputs
        .remove("latent")
        .context("expected decoder input latent")?;
    let mut doc = DocumentBuilder::new();
    let (model, parts) = sampling::register(&mut doc, stage, [])?;
    doc.program("decode", |body| {
        let latent = body.input("latent", latent)?;
        body.output(
            "audio",
            sampling::result(waveform_shape(decoder.channels, "samples")),
        )?;
        let decoded = body.invoke(&parts["vae"], bind([("latent", &latent)]), ["audio".into()])?;
        body.emit("audio", &decoded["audio"], Mode::Replace, None)
    })?;
    doc.default_program("decode")?;
    doc.interface(
        "wav",
        wav(decoder.channels, decoder.sample_rate)?.interface("decode")?,
    )?;
    Ok(model.finish_program(doc.finish(Default::default())?)?)
}

use nxrt_metadata::{
    MetadataError,
    program::{
        Constant, Dtype, Input, Scalar, TensorType,
        builder::{Body, Value},
    },
};
use nxrt_mobius::models::diffusion::policy::edm;
use sampling::Components;

const SCHEDULERS: &[&str] = &[
    "EDMDPMSolverMultistepScheduler",
    "CosineDPMSolverMultistepScheduler",
];

fn edm_schedule(root: &Path, limits: Limits, declared: Option<&str>) -> Result<edm::Schedule> {
    let source =
        Component::read_one_of(root.join("scheduler"), Role::Scheduler, SCHEDULERS, limits)?;
    ensure!(
        declared.is_none_or(|name| name == source.class),
        "scheduler config disagrees with model_index.json"
    );
    let cosine = source.class == "CosineDPMSolverMultistepScheduler";
    let c = &source.config;
    let option = |key: &str, expected: serde_json::Value| -> Result<()> {
        ensure!(
            c.get(key).is_none_or(|v| *v == expected),
            "unsupported EDM {key}, expected {expected}"
        );
        Ok(())
    };
    option("algorithm_type", "dpmsolver++".into())?;
    option("solver_type", "midpoint".into())?;
    option("solver_order", 2.into())?;
    option("thresholding", false.into())?;
    option("final_sigmas_type", "zero".into())?;
    let number =
        |key: &str, default: f32| -> Result<f32> {
            match c.get(key) {
                None => Ok(default),
                Some(v) => Ok(serde_json::from_value(v.clone())
                    .with_context(|| format!("invalid EDM {key}"))?),
            }
        };
    let spacing =
        if c["sigma_schedule"] == "exponential" || (cosine && c.get("sigma_schedule").is_none()) {
            edm::Spacing::Exponential
        } else {
            option("sigma_schedule", "karras".into())?;
            edm::Spacing::Karras(number("rho", 7.)?)
        };
    let velocity =
        c["prediction_type"] == "v_prediction" || (cosine && c.get("prediction_type").is_none());
    if !velocity {
        option("prediction_type", "epsilon".into())?;
    }
    Ok(edm::Schedule {
        solver: if cosine {
            edm::Solver::CosineSde
        } else {
            edm::Solver::Deterministic
        },
        min: number("sigma_min", if cosine { 0.3 } else { 0.002 })?,
        max: number("sigma_max", if cosine { 500. } else { 80. })?,
        data: number("sigma_data", if cosine { 1. } else { 0.5 })?,
        spacing,
        velocity,
    })
}

/// Denoise one full clip from projected context and duration embeddings.
/// Both conditioning inputs take two rows, negative then positive.
pub fn import_conditioned_stable_audio(
    root: &Path,
    count: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
    sample(root, count, config, weights, limits, admission, None)
}

fn sample(
    root: &Path,
    count: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
    tower: Option<text::TextTower>,
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
    ensure!(
        (1..=edm::MAX_STEPS).contains(&count),
        "invalid EDM step count {count}"
    );
    let schedule = edm_schedule(root, config, tower.as_ref().map(|t| t.scheduler.as_str()))?;
    let (dit, shape) = crate::audio::stable_audio(
        &root.join("transformer"),
        config,
        weights,
        limits,
        admission.clone(),
    )?;
    let decoder = crate::audio::oobleck::decode(
        &root.join("vae"),
        config,
        weights,
        limits,
        admission.clone(),
    )?;
    let [_, channels, frames] = shape;
    ensure!(
        channels == decoder.latent_channels,
        "audio transformer and decoder latent channels differ"
    );
    let transformer = Stage::learned("transformer", dit)?;
    let ports = transformer.ports()?;
    ensure!(
        ports.outputs["noise_pred"].shape[1] == ports.inputs["sample"].shape[1],
        "EDM requires matching input and output channels"
    );
    let guidance = tower.as_ref().map_or(7., |t| t.guidance);
    ensure!(guidance.is_finite(), "invalid audio guidance");
    let (prefix, text) = if let Some(t) = tower {
        let (stages, params) = t.prepare(&decoder, frames, weights, limits, admission)?;
        (stages, Some(params))
    } else {
        (vec![], None)
    };
    let (mut inputs, _) =
        nxrt_mobius::assembly::program::tensor_ports(&transformer.graph, transformer.name)?;
    for key in ["encoder_hidden_states", "global_hidden_states"] {
        inputs
            .get_mut(key)
            .context("missing conditioning input")?
            .shape[0] = Dim::Fixed(2);
    }
    let layout = LatentShape::Packed {
        batch: 1,
        sequence: channels,
        width: frames,
    };
    let mut stages = vec![
        sampling::index_stage(limits)?,
        Stage::policy("draw_noise", noise::draw(limits, &shape)?),
        Stage::policy(
            "finite_guidance",
            nxrt_mobius::models::diffusion::policy::finite_guidance(limits)?,
        ),
        Stage::policy("sampling_grid", schedule.grid(shape, limits)?),
        Stage::policy(
            "coordinate",
            schedule.solver.coordinate(shape, limits, true)?,
        ),
        Stage::policy("guidance", layout.guidance(limits, DataType::Float32)?),
        Stage::policy("update", schedule.solver.update(shape, limits)?),
        Stage::learned("vae", decoder.component)?,
    ];

    if text.is_some() {
        stages.push(Stage::policy(
            "coordinate_positive",
            schedule.solver.coordinate(shape, limits, false)?,
        ));
    }
    let mut doc = DocumentBuilder::new();
    let (model, parts) =
        sampling::register(&mut doc, transformer, prefix.into_iter().chain(stages))?;
    let audio = wav(decoder.channels, decoder.sample_rate)?;
    let shape = shape.map(|n| Dim::Fixed(n as u64));
    let scale = serde_json::Number::from_f64(guidance.into()).context("invalid guidance")?;
    doc.default_program("seeded")?;
    for entry in ["seeded", "supplied"] {
        doc.program(entry, |body| {
            body.output(
                "audio",
                sampling::result(waveform_shape(decoder.channels, "samples")),
            )?;
            let scale = body.input_spec(
                "guidance_scale",
                Input {
                    dtype: Dtype::Float32,
                    shape: vec![],
                    default: Some(Scalar::Number(scale.clone())),
                    present_as: None,
                },
            )?;
            let (steps, repeat) = sampling::controls(body, count as i64)?;
            let seeded = entry == "seeded";
            let source = sampling::source(body, seeded, &shape)?;
            let step_seed = if schedule.solver == edm::Solver::CosineSde {
                Some(if seeded {
                    source.clone()
                } else {
                    body.constant(
                        "step_seed",
                        Constant {
                            dtype: Dtype::Uint64,
                            shape: vec![],
                            fill: Scalar::Number(0.into()),
                        },
                    )?
                })
            } else {
                None
            };
            let condition = if let Some(t) = &text {
                t.encode(body, &parts, &scale)?
            } else {
                Conditioning {
                    context: body.input(
                        "encoder_hidden_states",
                        inputs["encoder_hidden_states"].clone(),
                    )?,
                    global: body.input(
                        "global_hidden_states",
                        inputs["global_hidden_states"].clone(),
                    )?,
                    scale: checked_scale(body, &parts, &scale)?,
                    window: None,
                }
            };
            let initial = if seeded {
                body.invoke(
                    &parts["draw_noise"],
                    bind([("seed", &source)]),
                    ["samples".into()],
                )?["samples"]
                    .clone()
            } else {
                source
            };
            let grid = bind([("steps", &steps), ("noise", &initial)]);
            let schedule = body.invoke(
                &parts["sampling_grid"],
                grid,
                ["rows", "evaluations", "initial"].map(String::from),
            )?;
            let latent = condition.denoise(body, &parts, &schedule, &repeat, step_seed.as_ref())?;
            condition.decode(body, &parts, &latent)
        })?;
        doc.interface(entry, audio.interface(entry)?)?;
        if text.is_some() {
            doc.interface(
                &format!("{entry}_prompts"),
                nxrt_metadata::program::prompts::PromptRows {
                    tokenizer: "tokenizer.json".into(),
                    tokens: "input_ids".into(),
                    negative_present: "negative_present".into(),
                }
                .interface(entry)?,
            )?;
        }
    }
    let model = if let Some(t) = text {
        model.asset("tokenizer.json", t.bytes.into())?
    } else {
        model
    };
    Ok(model.finish_program(doc.finish(Default::default())?)?)
}

fn checked_scale(
    body: &mut Body,
    parts: &Components,
    scale: &Value,
) -> Result<Value, MetadataError> {
    Ok(body.invoke(
        &parts["finite_guidance"],
        bind([("guidance_scale", scale)]),
        ["scale".into()],
    )?["scale"]
        .clone())
}

struct Conditioning {
    scale: Value,
    context: Value,
    global: Value,
    window: Option<Window>,
}
struct Window {
    indices: Value,
    enabled: Value,
    start: Value,
    end: Value,
}

impl Conditioning {
    fn denoise(
        &self,
        body: &mut Body,
        parts: &Components,
        schedule: &nxrt_metadata::program::Names<Value>,
        repeat: &Value,
        step_seed: Option<&Value>,
    ) -> Result<Value, MetadataError> {
        let initial = &schedule["initial"];
        // Branch once so each loop has one consistent batch dimension.
        let sample = |body: &mut Body, single: Option<&Value>| -> Result<_, MetadataError> {
            let guided = single.is_none();
            let context = if let Some(indices) = single {
                body.invoke(
                    &parts["select_context"],
                    bind([
                        ("context", &self.context),
                        ("global", &self.global),
                        ("indices", indices),
                    ]),
                    ["text".into(), "timing".into()],
                )?
            } else {
                bind([("text", &self.context), ("timing", &self.global)])
            };
            body.repeat_indexed(
                &schedule["evaluations"],
                repeat,
                bind([("latent", initial), ("previous", initial)]),
                |body, carry, i| {
                    let index =
                        body.invoke(&parts["index"], bind([("iteration", i)]), ["step".into()])?;
                    let step = &index["step"];
                    let state = &carry["latent"];

                    let coord = if guided {
                        "coordinate"
                    } else {
                        "coordinate_positive"
                    };
                    let x = body.invoke(
                        &parts[coord],
                        bind([
                            ("schedule", &schedule["rows"]),
                            ("step", step),
                            ("state", state),
                        ]),
                        ["sample", "timestep", "row"].map(String::from),
                    )?;
                    let prediction = body.invoke(
                        &parts["transformer"],
                        bind([
                            ("sample", &x["sample"]),
                            ("timestep", &x["timestep"]),
                            ("encoder_hidden_states", &context["text"]),
                            ("global_hidden_states", &context["timing"]),
                        ]),
                        ["noise_pred".into()],
                    )?;
                    let mut estimate = prediction["noise_pred"].clone();
                    if guided {
                        estimate = body.invoke(
                            &parts["guidance"],
                            bind([("prediction", &estimate), ("guidance_scale", &self.scale)]),
                            ["estimate".into()],
                        )?["estimate"]
                            .clone();
                    }
                    let mut args = bind([("prediction", &estimate), ("row", &x["row"])]);
                    args.extend(bind([("state", state), ("previous", &carry["previous"])]));
                    if let Some(seed) = step_seed {
                        args.extend(bind([("step", step), ("seed", seed)]));
                    }
                    let updated = body.invoke(
                        &parts["update"],
                        args,
                        ["next", "current"].map(String::from),
                    )?;
                    Ok(bind([
                        ("latent", &updated["next"]),
                        ("previous", &updated["current"]),
                    ]))
                },
            )
        };
        let result = if let Some(window) = &self.window {
            body.branch(
                &window.enabled,
                |b| sample(b, None),
                |b| sample(b, Some(&window.indices)),
            )?
        } else {
            sample(body, None)?
        };

        Ok(result["latent"].clone())
    }
    fn decode(
        &self,
        body: &mut Body,
        parts: &Components,
        latent: &Value,
    ) -> Result<(), MetadataError> {
        let decode = |body: &mut Body, x: &Value| {
            body.invoke(&parts["vae"], bind([("latent", x)]), ["audio".into()])
        };
        let output = if let Some(window) = &self.window {
            let local = body.invoke(
                &parts["synthesis_window"],
                bind([
                    ("latent", latent),
                    ("start", &window.start),
                    ("end", &window.end),
                ]),
                ["frames", "local_start", "local_end"].map(String::from),
            )?;
            let decoded = decode(body, &local["frames"])?;
            body.invoke(
                &parts["crop"],
                bind([
                    ("wave", &decoded["audio"]),
                    ("start", &local["local_start"]),
                    ("end", &local["local_end"]),
                ]),
                ["audio".into()],
            )?
        } else {
            decode(body, latent)?
        };
        body.emit("audio", &output["audio"], Mode::Replace, None)
    }
}
