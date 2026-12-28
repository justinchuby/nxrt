//! Improved pseudo-numerical diffusion for unconditional waveform models.
use super::*;
use nxrt_mobius::{builder::Input, models::diffusion::policy::ipndm};

impl DanceDiffusion {
    /// One configured clip per invocation. Supply a UINT64 seed or FP32 normal noise [1,channels,samples].
    pub fn import_pipeline(
        &self,
        count: usize,
        weights: WeightLimits,
        limits: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ModelArtifact<WeightStore>> {
        ensure!(
            (1..=ipndm::MAX_STEPS).contains(&count),
            "IPNDM requires 1 to {} steps, got {count}",
            ipndm::MAX_STEPS
        );
        let shape = [1, self.channels(), self.sample_size()];
        let wave = contract("float32", &shape)?;
        let (wf, draw) = noise::choice(limits, &shape)?;
        let mut wf = step_control(wf, count)?
            .step(invoke(
                "sampling_grid",
                [("steps", "steps")],
                [("rows", "schedule"), ("evaluations", "count")],
            ))
            .media_output(
                "audio",
                WorkflowOutputRole::Audio,
                nxrt_metadata::OutputStage::PreAdapter,
                wave.clone(),
                nxrt_metadata::schema::MediaOutputContract {
                    container: nxrt_metadata::schema::MediaContainer::Wav,
                    encoding: nxrt_metadata::schema::MediaEncoding::PcmS16Le,
                    sample_rate_hz: Some(self.sample_rate().try_into()?),
                    source_sample_rate_hz: None,
                    channels: Some(self.channels().try_into()?),
                    delivery: Default::default(),
                    prevent_clipping: false,
                },
            );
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
        let mut g = GraphBuilder::new(limits);
        let raw = g.input(
            "raw",
            DataType::Float32,
            shape.into_iter().map(Into::into).collect(),
        )?;
        let audio = g.ops().onnx(
            "Clip",
            &[(&raw).into(), Input::F32(-1.), Input::F32(1.)],
            &[],
        )?;
        g.output("audio", &audio)?;
        let stages = [
            draw,
            Stage::policy("sampling_grid", ipndm::grid(limits)?),
            Stage::policy("coordinate", ipndm::coordinate(limits)?),
            Stage::policy("update", ipndm::update(shape, limits)?),
            Stage::policy("clip_audio", g.finish()?),
        ];
        let unet = Stage::learned("unet", self.import_unet(weights, limits, admission)?)?;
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
            .step(invoke("clip_audio", [("raw", "wave")], [("audio", "pcm")]))
            .emit("audio", "pcm", WorkflowEmitMode::Replace);
        let metadata = MetadataBuilder::new().workflow(wf.build()?).build()?;
        Ok(model.metadata(metadata)?.finish()?)
    }
}
