//! Waveform and latent audio sampling workflows.
use super::*;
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
    ) -> Result<ModelArtifact<WeightStore>> {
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
    ) -> Result<ModelArtifact<WeightStore>> {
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
        let mut wave = contract("float32", &[1, self.channels(), self.sample_size()])?;
        wave.shape[2] = TensorDimension::Symbol("padded_samples".into());
        let mut output = wave.clone();
        output.shape[2] = TensorDimension::Symbol("output_samples".into());
        let (wf, draw) = noise::waveform(limits, wave.clone(), profile, self.sample_size())?;
        let mut wf = step_control(wf, count)?.step(invoke(
            "sampling_grid",
            [
                ("steps", "steps"),
                ("wave", "initial_noise"),
                ("samples_present", "samples_present"),
                ("audio_samples", "requested_audio_samples"),
            ],
            [
                ("rows", "schedule"),
                ("evaluations", "count"),
                ("output_samples", "clip_length"),
            ],
        ));
        wf = waveform_output(wf, output, self.sample_rate(), self.channels())?;
        let mut carried = vec![];
        for (name, next) in [
            ("wave", "updated"),
            ("previous", "current"),
            ("older", "previous"),
            ("oldest", "older"),
        ] {
            wf = wf.state(name, state_cell(wave.clone(), "initial_noise"));
            carried.push(WorkflowCarry {
                cell: name.into(),
                initial: Some("initial_noise".into()),
                next: next.into(),
            });
        }
        let stages = [
            draw,
            Stage::policy(
                "sampling_grid",
                ipndm::grid_with_geometry(limits, Some(profile))?,
            ),
            Stage::policy("coordinate", ipndm::coordinate(limits)?),
            Stage::policy("update", ipndm::waveform_update(self.channels(), limits)?),
            Stage::policy("clip_audio", profile.finish(limits)?),
        ];
        let unet = Stage::learned("unet", self.build_unet(weights, limits, admission, true)?)?;
        let (mut wf, model) = register_stages(wf, unet, stages)?;
        let steps = vec![
            invoke(
                "coordinate",
                [("schedule", "schedule"), ("step", "index")],
                [("time", "time"), ("row", "row")],
            ),
            invoke(
                "unet",
                [("sample", "wave"), ("time", "time")],
                [("prediction", "prediction")],
            ),
            invoke(
                "update",
                [
                    ("step", "index"),
                    ("wave", "wave"),
                    ("row", "row"),
                    ("prediction", "prediction"),
                    ("previous", "previous"),
                    ("older", "older"),
                    ("oldest", "oldest"),
                ],
                [("next", "updated"), ("current", "current")],
            ),
        ];
        wf = wf
            .step(sampling_loop(steps, carried)?)
            .step(invoke(
                "clip_audio",
                [("raw", "wave"), ("audio_samples", "clip_length")],
                [("audio", "pcm")],
            ))
            .emit("audio", "pcm", WorkflowEmitMode::Replace);
        let metadata = MetadataBuilder::new().workflow(wf.build()?).build()?;
        Ok(model.metadata(metadata)?.finish()?)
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
) -> Result<ModelArtifact<WeightStore>> {
    let decoder = crate::audio::oobleck::decode(dir, config, weights, limits, admission)?;
    let stage = Stage::learned("vae", decoder.component)?;
    let ports = stage.ports()?;
    let wf = WorkflowBuilder::new().application_input(
        "latent",
        "latent",
        ports.inputs["latent"].clone(),
    );
    let (wf, model) = register_stages(wf, stage, [])?;
    finish_decoder(wf, model, decoder.channels, decoder.sample_rate, None)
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
