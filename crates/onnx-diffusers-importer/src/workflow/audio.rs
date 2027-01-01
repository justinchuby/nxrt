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

fn waveform_output(
    wf: WorkflowBuilder,
    output: TensorContract,
    rate: usize,
    channels: usize,
) -> Result<WorkflowBuilder> {
    Ok(wf.media_output(
        "audio",
        WorkflowOutputRole::Audio,
        nxrt_metadata::OutputStage::PreAdapter,
        output,
        nxrt_metadata::schema::MediaOutputContract {
            container: nxrt_metadata::schema::MediaContainer::Wav,
            encoding: nxrt_metadata::schema::MediaEncoding::PcmS16Le,
            sample_rate_hz: Some(rate.try_into()?),
            source_sample_rate_hz: None,
            channels: Some(channels.try_into()?),
            delivery: Default::default(),
            prevent_clipping: false,
        },
    ))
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

fn finish_decoder(
    wf: WorkflowBuilder,
    model: ModelAssembly<WeightStore>,
    channels: usize,
    rate: usize,
    assets: Option<text::Assets>,
) -> Result<ModelArtifact<WeightStore>> {
    let mut output = contract("float32", &[1, channels, 1])?;
    output.shape[2] = TensorDimension::Symbol("samples".into());
    let wf = waveform_output(wf, output, rate, channels)?;
    let decode = |source| invoke("vae", [("latent", source)], [("audio", "decoded")]);
    let wf = if assets.is_some() {
        wf.step(invoke(
            "synthesis_window",
            [("latent", "latent"), ("start", "start"), ("end", "end")],
            [
                ("frames", "decode_frames"),
                ("local_start", "crop_start"),
                ("local_end", "crop_end"),
            ],
        ))
        .step(decode("decode_frames"))
        .step(invoke(
            "crop",
            [
                ("wave", "decoded"),
                ("start", "crop_start"),
                ("end", "crop_end"),
            ],
            [("audio", "pcm")],
        ))
        .emit("audio", "pcm", WorkflowEmitMode::Replace)
    } else {
        wf.step(decode("latent"))
            .emit("audio", "decoded", WorkflowEmitMode::Replace)
    };
    let builder = MetadataBuilder::new().workflow(wf.build()?);
    let (model, builder) = if let Some(assets) = assets {
        assets.attach(model, builder)?
    } else {
        (model, builder)
    };
    let metadata = builder.build()?;
    Ok(model.metadata(metadata)?.finish()?)
}
use nxrt_mobius::models::diffusion::policy::edm;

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
) -> Result<ModelArtifact<WeightStore>> {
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
) -> Result<ModelArtifact<WeightStore>> {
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
    let (prefix, assets, wf) = if let Some(t) = tower {
        let (stages, assets, wf) = t.prepare(&decoder, frames, weights, limits, admission)?;
        (stages, Some(assets), wf)
    } else {
        let mut wf = WorkflowBuilder::new();
        for name in ["encoder_hidden_states", "global_hidden_states"] {
            let mut input = ports.inputs[name].clone();
            input.shape[0] = TensorDimension::Fixed(2);
            wf = wf.application_input(name, name, input);
        }
        (vec![], None, wf)
    };
    let (mut wf, draw) = noise::choice(wf, limits, &shape)?;
    let mut stochastic = Vec::new();
    if schedule.solver == edm::Solver::CosineSde {
        wf = noise::scalar_default(
            wf,
            "seed",
            "seed_present".into(),
            0,
            "step_seed".into(),
            "uint64",
        )?;
        stochastic.extend([("step", "index"), ("seed", "step_seed")]);
    }
    wf = guidance_control(step_control(wf, count)?, guidance)?.step(invoke(
        "sampling_grid",
        [("steps", "steps"), ("noise", "initial_noise")],
        [
            ("rows", "schedule"),
            ("evaluations", "count"),
            ("initial", "initial"),
        ],
    ));
    let mut carried = vec![];
    for (name, next) in [("latent", "updated"), ("previous", "current")] {
        wf = wf.state(name, state_cell(contract("float32", &shape)?, "initial"));
        carried.push(WorkflowCarry {
            cell: name.into(),
            initial: Some("initial".into()),
            next: next.into(),
        });
    }
    let layout = LatentShape::Packed {
        batch: 1,
        sequence: channels,
        width: frames,
    };
    let mut stages = vec![
        draw,
        Stage::policy("sampling_grid", schedule.grid(shape, limits)?),
        Stage::policy(
            "coordinate",
            schedule.solver.coordinate(shape, limits, true)?,
        ),
        Stage::policy("guidance", layout.guidance(limits, DataType::Float32)?),
        Stage::policy("update", schedule.solver.update(shape, limits)?),
        Stage::learned("vae", decoder.component)?,
    ];
    let coordinate = |component| {
        invoke(
            component,
            [
                ("schedule", "schedule"),
                ("step", "index"),
                ("state", "latent"),
            ],
            [("timestep", "time"), ("sample", "sample"), ("row", "row")],
        )
    };
    let (single, row) = if assets.is_some() {
        stages.push(Stage::policy(
            "coordinate_positive",
            schedule.solver.coordinate(shape, limits, false)?,
        ));
        (Some(coordinate("coordinate_positive")), "selected_row")
    } else {
        (None, "row")
    };
    let (wf, model) = register_stages(wf, transformer, prefix.into_iter().chain(stages))?;
    let prediction = invoke(
        "transformer",
        [
            ("sample", "sample"),
            ("timestep", "time"),
            ("encoder_hidden_states", "encoder_hidden_states"),
            ("global_hidden_states", "global_hidden_states"),
        ],
        [("noise_pred", "prediction")],
    );
    let (mut body, estimate) = guided_prediction(
        coordinate("coordinate"),
        [prediction],
        single,
        "guidance_scale",
        [("selected_row", "row", "row")],
    );
    body.push(invoke(
        "update",
        [
            ("state", "latent"),
            ("previous", "previous"),
            ("prediction", estimate),
            ("row", row),
        ]
        .into_iter()
        .chain(stochastic),
        [("next", "updated"), ("current", "current")],
    ));
    let wf = wf.step(sampling_loop(body, carried)?);
    finish_decoder(wf, model, decoder.channels, decoder.sample_rate, assets)
}
