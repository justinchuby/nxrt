//! Improved pseudo-numerical diffusion for unconditional waveform models.
use super::*;
use nxrt_mobius::builder::Input;

const WIDTH: usize = 9;

fn schedule(count: usize) -> Result<Vec<ScalarValue>> {
    ensure!(
        (1..=10000).contains(&count),
        "IPNDM requires 1 to 10000 steps, got {count}"
    );
    let at = |i: usize| {
        let phase = (count - i) as f32 / count as f32 * std::f32::consts::FRAC_PI_2;
        let sigma = phase.sin().powi(2);
        ((1. - sigma * sigma).sqrt(), sigma)
    };
    let mut table = Vec::with_capacity(count * WIDTH);
    let (mut alpha, mut sigma) = at(0);
    for i in 0..count {
        let (a, s) = at(i + 1);
        let time = sigma.atan2(alpha) / std::f32::consts::FRAC_PI_2;
        // Extrapolate the transformed estimates, never the raw UNet outputs.
        let history = match i {
            0 => [1., 0., 0., 0.],
            1 => [1.5, -0.5, 0., 0.],
            2 => [23. / 12., -16. / 12., 5. / 12., 0.],
            _ => [55. / 24., -59. / 24., 37. / 24., -9. / 24.],
        };
        table.extend(
            [time, alpha, sigma, a, s]
                .into_iter()
                .chain(history)
                .map(|x| ScalarValue::Float(x.into())),
        );
        (alpha, sigma) = (a, s);
    }
    Ok(table)
}

fn coordinate(count: usize, limits: GraphLimits) -> Result<Stage> {
    let mut g = GraphBuilder::new(limits);
    let table = g.input("table", DataType::Float32, vec![count.into(), WIDTH.into()])?;
    let step = g.input("step", DataType::Int64, vec![])?;
    let mut op = g.ops();
    let row = op.onnx("Gather", &[(&table).into(), (&step).into()], &[])?;
    let t = op.onnx("Gather", &[(&row).into(), Input::I64(0)], &[])?;
    g.output("time", &t)?;
    g.output("row", &row)?;
    Ok(Stage::policy("coordinate", g.finish()?))
}

fn update(shape: [usize; 3], limits: GraphLimits) -> Result<Stage> {
    let mut g = GraphBuilder::new(limits);
    let f = DataType::Float32;
    let row = g.input("row", f, vec![WIDTH.into()])?;
    let mut input = |name| g.input(name, f, shape.into_iter().map(Into::into).collect());
    let x = input("wave")?;
    let y = input("prediction")?;
    let prior = [input("previous")?, input("older")?, input("oldest")?];
    let mut op = g.ops();
    let mut get = |i| op.onnx("Gather", &[(&row).into(), Input::I64(i)], &[]);
    let (a, s, next_a, next_s) = (get(1)?, get(2)?, get(3)?, get(4)?);
    let gains = [get(5)?, get(6)?, get(7)?, get(8)?];
    let sample = op.mul(&x, &s)?;
    let residual = op.mul(&y, &a)?;
    let current = op.add(&sample, &residual)?;
    let mut estimate = op.mul(&current, &gains[0])?;
    for (value, gain) in prior.iter().zip(&gains[1..]) {
        let term = op.mul(value, gain)?;
        estimate = op.add(&estimate, &term)?;
    }
    let scaled = op.mul(&s, &estimate)?;
    let denoised = op.onnx("Sub", &[(&x).into(), (&scaled).into()], &[])?;
    // Preserve the reference operation order at alpha=0 on the first step.
    let denom = op.onnx("Max", &[(&a).into(), Input::F32(1e-8)], &[])?;
    let clean = op.onnx("Div", &[(&denoised).into(), (&denom).into()], &[])?;
    let base = op.mul(&clean, &next_a)?;
    let offset = op.mul(&estimate, &next_s)?;
    let next = op.add(&base, &offset)?;
    g.output("current", &current)?;
    g.output("next", &next)?;
    Ok(Stage::policy("update", g.finish()?))
}

impl DanceDiffusion {
    /// One configured clip per invocation. Supply FP32 normal noise [1,channels,samples].
    pub fn import_pipeline(
        &self,
        count: usize,
        weights: WeightLimits,
        limits: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ModelArtifact<WeightStore>> {
        let table = schedule(count)?;
        let shape = [1, self.channels(), self.sample_size()];
        let wave = contract("float32", &shape)?;
        let integer = contract("int64", &[])?;
        let mut wf = WorkflowBuilder::new()
            .application_input("noise", "noise", wave.clone())
            .literal_input(
                "schedule",
                contract("float32", &[count, WIDTH])?,
                LiteralValue::Elements(table),
            )
            .literal_input(
                "count",
                integer.clone(),
                LiteralValue::Scalar(ScalarValue::Integer(i64::try_from(count)?)),
            )
            .literal_input(
                "repeat",
                contract("bool", &[])?,
                LiteralValue::Scalar(ScalarValue::Bool(true)),
            )
            .output("audio", WorkflowOutputRole::Tensor, wave.clone());
        let mut carried = vec![];
        for (name, next) in [
            ("wave", "updated"),
            ("previous", "current"),
            ("older", "previous"),
            ("oldest", "older"),
        ] {
            wf = wf.state(
                name,
                nxrt_metadata::WorkflowStateCell {
                    contract: wave.clone(),
                    class: Default::default(),
                    scope: nxrt_metadata::WorkflowStateScope::Invocation,
                    initializer: "noise".into(),
                    recurrence: nxrt_metadata::ShapeRecurrence::Invariant,
                    management: Default::default(),
                    release_boundary: None,
                    service_group: None,
                    session: None,
                },
            );
            carried.push(WorkflowCarry {
                cell: name.into(),
                initial: Some("noise".into()),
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
            coordinate(count, limits)?,
            update(shape, limits)?,
            Stage::policy("clip_audio", g.finish()?),
        ];
        let unet = Stage::learned("unet", self.import_unet(weights, limits, admission)?)?;
        let (mut wf, model) = register_stages(wf, unet, stages)?;
        let steps = vec![
            invoke(
                "coordinate",
                [("table", "schedule"), ("step", "index")],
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
            .step(WorkflowStep::Loop {
                setup: vec![],
                steps,
                continue_when: "repeat".into(),
                max_iterations: "count".into(),
                termination: Default::default(),
                iteration: Some(Box::new(WorkflowLoopIteration {
                    locality_group: None,
                    value: "index".into(),
                    contract: integer,
                })),
                carried,
                carried_groups: vec![],
            })
            .step(invoke("clip_audio", [("raw", "wave")], [("audio", "pcm")]))
            .emit("audio", "pcm", WorkflowEmitMode::Replace);
        let metadata = MetadataBuilder::new().workflow(wf.build()?).build()?;
        Ok(model.metadata(metadata)?.finish()?)
    }
}
