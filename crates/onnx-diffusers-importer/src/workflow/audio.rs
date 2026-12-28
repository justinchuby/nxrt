//! Improved pseudo-numerical diffusion for unconditional waveform models.
use super::*;
use nxrt_mobius::models::diffusion::policy::{geometry::WaveGeometry, ipndm};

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
    let mut output = contract("float32", &[1, decoder.channels, 1])?;
    output.shape[2] = TensorDimension::Symbol("samples".into());
    let wf = WorkflowBuilder::new().application_input(
        "latent",
        "latent",
        ports.inputs["latent"].clone(),
    );
    let (wf, model) = register_stages(wf, stage, [])?;
    let wf = waveform_output(wf, output, decoder.sample_rate, decoder.channels)?
        .step(invoke("vae", [("latent", "latent")], [("audio", "pcm")]))
        .emit("audio", "pcm", WorkflowEmitMode::Replace);
    let metadata = MetadataBuilder::new().workflow(wf.build()?).build()?;
    Ok(model.metadata(metadata)?.finish()?)
}
