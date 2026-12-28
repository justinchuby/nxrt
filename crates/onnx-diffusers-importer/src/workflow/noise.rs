//! A caller supplies exactly one of the two noise sources. Both arms
//! publish the same SSA contract without copying the explicit input.
use super::*;
use nxrt_metadata::WorkflowBranchOutput;
use nxrt_mobius::state::RngDistribution;

pub(super) fn choice(limits: GraphLimits, shape: &[usize]) -> Result<(WorkflowBuilder, Stage)> {
    let mut graph = GraphBuilder::new(limits);
    let seed = graph.input("seed", DataType::Uint64, vec![])?;
    let mut op = graph.ops();
    let root = op.philox_root(&seed)?;
    let (samples, _) = op.philox_draw(&root, shape, RngDistribution::Normal)?;
    graph.output("samples", &samples)?;
    let stage = Stage::policy("draw_noise", graph.finish()?);

    let draw = invoke("draw_noise", [("seed", "seed")], [("samples", "samples")]);
    // A missing branch case rejects the invalid combination before invoking a tower.
    let only_noise = WorkflowStep::Branch {
        predicate: "seed_present".into(),
        cases: BTreeMap::from([("false".into(), WorkflowStep::Sequence { steps: vec![] })]),
        default: None,
        outputs: Default::default(),
    };
    let only_seed = WorkflowStep::Branch {
        predicate: "seed_present".into(),
        cases: BTreeMap::from([("true".into(), draw)]),
        default: None,
        outputs: BTreeMap::from([(
            "drawn".into(),
            WorkflowBranchOutput {
                cases: BTreeMap::from([("true".into(), "samples".into())]),
                default: None,
            },
        )]),
    };
    Ok((
        WorkflowBuilder::new()
            .optional_application_input("seed", "seed", contract("uint64", &[])?, "seed_present")
            .optional_application_input(
                "noise",
                "noise",
                contract("float32", shape)?,
                "noise_present",
            )
            .step(WorkflowStep::Branch {
                predicate: "noise_present".into(),
                cases: BTreeMap::from([("true".into(), only_noise), ("false".into(), only_seed)]),
                default: None,
                outputs: BTreeMap::from([(
                    "initial_noise".into(),
                    WorkflowBranchOutput {
                        cases: BTreeMap::from([
                            ("true".into(), "noise".into()),
                            ("false".into(), "drawn".into()),
                        ]),
                        default: None,
                    },
                )]),
            }),
        stage,
    ))
}
pub(super) fn latents(
    mode: NoiseInput,
    limits: GraphLimits,
    latent: [usize; 4],
) -> Result<(WorkflowBuilder, Stage)> {
    let [b, c, h, w] = latent;
    match mode {
        NoiseInput::Supplied | NoiseInput::Edit { .. } | NoiseInput::ImageEdit { .. } => {
            choice(limits, &latent)
        }
        NoiseInput::FrameWalk | NoiseInput::AnchoredFrameWalk => {
            let endpoint = [1, c, h, w];
            let angles = (0..b)
                .map(|frame| {
                    let t = frame as f64 / (b - 1) as f64;
                    let (sin, cos) = (t * std::f64::consts::FRAC_PI_2).sin_cos();
                    if frame == b - 1 {
                        [0., 1.]
                    } else {
                        [cos as f32, sin as f32]
                    }
                })
                .collect::<Vec<_>>();
            let stage = Stage::policy("walk", mix_latents(limits, endpoint, &angles)?);
            Ok((
                WorkflowBuilder::new()
                    .application_input(
                        "start_noise",
                        "start_noise",
                        contract("float32", &endpoint)?,
                    )
                    .application_input("end_noise", "end_noise", contract("float32", &endpoint)?)
                    .step(invoke(
                        "walk",
                        [("source", "start_noise"), ("noise", "end_noise")],
                        [("mixed", "initial_noise")],
                    )),
                stage,
            ))
        }
        NoiseInput::Philox => {
            let mut g = GraphBuilder::new(limits);
            let stream = g.input("stream", DataType::Uint32, vec![6.into()])?;
            let (values, _) = g.ops().philox_draw(
                &stream,
                &latent,
                nxrt_mobius::state::RngDistribution::Normal,
            )?;
            g.output("samples", &values)?;
            let stage = Stage::policy("draw_noise", g.finish()?);
            Ok((
                WorkflowBuilder::new()
                    .application_input("stream", "stream", contract("uint32", &[6])?)
                    .step(invoke(
                        "draw_noise",
                        [("stream", "stream")],
                        [("samples", "initial_noise")],
                    )),
                stage,
            ))
        }
    }
}
fn mix_latents(limits: GraphLimits, latent: [usize; 4], gains: &[[f32; 2]]) -> Result<Graph> {
    let f = DataType::Float32;
    let mut g = GraphBuilder::new(limits);
    let dims = || latent.iter().copied().map(Into::into).collect();
    let source = g.input("source", f, dims())?;
    let noise = g.input("noise", f, dims())?;
    let mut op = g.ops();
    let mut scale = |x: &_, column: usize| {
        let k = op.constant(&TensorData::from_raw(
            f,
            vec![gains.len(), 1, 1, 1],
            gains.iter().flat_map(|v| v[column].to_le_bytes()).collect(),
        ))?;
        op.mul(x, &k)
    };
    let x = scale(&source, 0)?;
    let z = scale(&noise, 1)?;
    let mixed = op.add(&x, &z)?;
    g.output("mixed", &mixed)?;
    Ok(g.finish()?)
}
