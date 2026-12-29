//! A caller supplies exactly one of the two noise sources. Both arms
//! publish the same SSA contract without copying the explicit input.
use super::*;
use nxrt_metadata::WorkflowBranchOutput;
use nxrt_mobius::state::RngDistribution;

pub(super) fn choice(
    wf: WorkflowBuilder,
    limits: GraphLimits,
    shape: &[usize],
) -> Result<(WorkflowBuilder, Stage)> {
    let mut graph = GraphBuilder::new(limits);
    let seed = graph.input("seed", DataType::Uint64, vec![])?;
    let mut op = graph.ops();
    let root = op.philox_root(&seed)?;
    let samples = op.philox_samples(&root, shape, RngDistribution::Normal)?;
    graph.output("samples", &samples)?;
    select(
        wf,
        contract("float32", shape)?,
        graph.finish()?,
        vec![("seed", "seed")],
    )
}

pub(super) fn extent_default(
    wf: WorkflowBuilder,
    name: &str,
    predicate: String,
    extent: usize,
    destination: String,
) -> Result<WorkflowBuilder> {
    scalar_default(wf, name, predicate, extent, destination, "int64")
}

pub(super) fn scalar_default(
    wf: WorkflowBuilder,
    name: &str,
    predicate: String,
    extent: usize,
    destination: String,
    dtype: &str,
) -> Result<WorkflowBuilder> {
    let default = format!("default_{name}");
    Ok(wf
        .literal_input(
            &default,
            contract(dtype, &[])?,
            LiteralValue::Scalar(ScalarValue::Integer(i64::try_from(extent)?)),
        )
        .step(WorkflowStep::Branch {
            predicate,
            cases: ["true", "false"]
                .map(|key| (key.into(), WorkflowStep::Sequence { steps: vec![] }))
                .into(),
            default: None,
            outputs: BTreeMap::from([(
                destination,
                WorkflowBranchOutput {
                    cases: BTreeMap::from([
                        ("true".into(), name.into()),
                        ("false".into(), default),
                    ]),
                    default: None,
                },
            )]),
        }))
}

pub(super) fn waveform(
    limits: GraphLimits,
    wave: TensorContract,
    profile: nxrt_mobius::models::diffusion::policy::geometry::WaveGeometry,
    default: usize,
) -> Result<(WorkflowBuilder, Stage)> {
    let wf = WorkflowBuilder::new().optional_application_input(
        "audio_samples",
        "audio_samples",
        contract("int64", &[])?,
        "samples_present",
    );
    let wf = extent_default(
        wf,
        "audio_samples",
        "samples_present".into(),
        default,
        "requested_audio_samples".into(),
    )?;
    select(
        wf,
        wave,
        profile.draw(limits)?,
        vec![
            ("seed", "seed"),
            ("audio_samples", "requested_audio_samples"),
        ],
    )
}

pub(super) fn latent_contract(latent: &[usize; 4], batch: ImageBatch) -> Result<TensorContract> {
    let mut port = spatial_contract(latent, "latent", batch.dynamic())?;
    if batch.frame_limit().is_some() {
        port.shape[0] = TensorDimension::Fixed(1);
        port.shape
            .insert(2, TensorDimension::Symbol("frames".into()));
    }
    Ok(port)
}

/// All programs draw through one component. Each edit derives geometry
/// from its own source before selecting or allocating noise.
pub(super) fn spatial_requests(
    base: WorkflowBuilder,
    options: &TokenPipelineOptions,
    latent: [usize; 4],
    profile: ImageGeometry,
    text_grid: impl FnOnce() -> Result<nxrt_mobius::models::diffusion::policy::schedule::Grid>,
    stages: &mut Vec<Stage>,
) -> Result<ImageRequests> {
    let limits = options.graph_limits;
    let source = options.noise.edit().map(|(source, _)| source);
    let sibling = if source.is_some() {
        let text = spatial(base.clone(), limits, latent, profile, None, stages)?;
        let grid = text_grid()?;
        let text = scheduled(text, options.steps, &grid, Some(profile), None, "text_grid")?;
        stages.push(Stage::policy(
            "text_grid",
            grid.build_with_geometry(limits, None, Some(profile))?,
        ));
        Some(text)
    } else {
        None
    };
    let latent_request = if matches!(source, Some(EditSource::Rgb)) {
        Some(spatial(
            base.clone(),
            limits,
            latent,
            profile,
            Some(SpatialSource::Edit(EditSource::Latent)),
            stages,
        )?)
    } else {
        None
    };
    let request = spatial(
        base,
        limits,
        latent,
        profile,
        source.map(SpatialSource::Edit),
        stages,
    )?;
    stages.push(Stage::policy("draw_noise", profile.draw(limits)?));
    Ok(ImageRequests {
        primary: request,
        generation: sibling,
        latent: latent_request,
    })
}

#[derive(Clone, Copy)]
pub(super) enum SpatialSource {
    Edit(EditSource),
    Control,
}

pub(super) fn spatial(
    mut wf: WorkflowBuilder,
    limits: GraphLimits,
    latent: [usize; 4],
    profile: ImageGeometry,
    source: Option<SpatialSource>,
    stages: &mut Vec<Stage>,
) -> Result<WorkflowBuilder> {
    let mut axes = vec![
        (
            "height",
            nxrt_metadata::RuntimeInputRole::Height,
            latent[2] * profile.expansion,
        ),
        (
            "width",
            nxrt_metadata::RuntimeInputRole::Width,
            latent[3] * profile.expansion,
        ),
    ];
    if profile.batch.dynamic() {
        axes.push((
            "batch",
            nxrt_metadata::RuntimeInputRole::BatchSize,
            profile.batch.frame_limit().unwrap_or(latent[0]),
        ));
    } else {
        wf = wf.literal_input(
            "requested_batch",
            contract("int64", &[])?,
            LiteralValue::Scalar(ScalarValue::Integer(i64::try_from(latent[0])?)),
        );
    }
    let mut inputs = BTreeMap::new();
    let mut outputs = BTreeMap::new();
    for (name, role, extent) in axes {
        let present = format!("{name}_present");
        let requested = format!("requested_{name}");
        let (predicate, destination) = if source.is_some() {
            // The edit source makes every axis mandatory for both the RNG
            // and explicit noise. User overrides must match it.
            let supplied = format!("{name}_supplied");
            let candidate = format!("candidate_{name}");
            inputs.insert(name.to_owned(), candidate.clone());
            inputs.insert(present.clone(), supplied.clone());
            outputs.insert(format!("resolved_{name}"), requested);
            wf = wf.literal_input(
                present,
                contract("bool", &[])?,
                LiteralValue::Scalar(ScalarValue::Bool(true)),
            );
            (supplied, candidate)
        } else {
            (present, requested)
        };
        wf = wf.optional_application_control(
            name,
            name,
            contract("int64", &[])?,
            role,
            predicate.clone(),
        );
        wf = extent_default(wf, name, predicate, extent, destination)?;
    }
    if let Some(input) = source {
        let (source, name) = match input {
            SpatialSource::Edit(EditSource::Rgb) => (EditSource::Rgb, "source_image"),
            SpatialSource::Edit(EditSource::Latent) => (EditSource::Latent, "source_latent"),
            SpatialSource::Control => (EditSource::Rgb, "control_image"),
        };
        let dims = match source {
            EditSource::Latent => latent,
            EditSource::Rgb => [
                profile.batch.frame_limit().unwrap_or(latent[0]),
                3,
                latent[2] * profile.expansion,
                latent[3] * profile.expansion,
            ],
        };
        let geometry = match source {
            EditSource::Rgb => "source_geometry",
            EditSource::Latent => "latent_geometry",
        };
        let stage = Stage::policy(geometry, profile.source_geometry(limits, source)?);
        inputs.insert("source".into(), name.into());
        wf = wf
            .application_input(name, name, spatial_contract(&dims, "source", true)?)
            .step(WorkflowStep::Invoke {
                component: stage.name.into(),
                inputs,
                outputs,
                state_groups: Default::default(),
            });
        stages.push(stage);
    }
    let mut feeds = vec![
        ("seed", "seed"),
        ("batch", "requested_batch"),
        ("height", "requested_height"),
        ("width", "requested_width"),
    ];
    if matches!(profile.batch, ImageBatch::PromptRows { .. }) {
        feeds.extend([("batch_present", "batch_present"), ("ids", "input_ids")]);
        if profile.time_id_rows.is_some() {
            feeds.push(("ids_2", "input_ids_2"));
        }
    }
    if matches!(profile.batch, ImageBatch::ClassLabels) {
        feeds.extend([
            ("batch_present", "batch_present"),
            ("labels", "class_labels"),
        ]);
    }
    selection(
        wf,
        latent_contract(&latent, profile.batch)?,
        feeds,
        if matches!(source, Some(SpatialSource::Edit(_))) {
            "edit_noise"
        } else {
            "initial_noise"
        },
    )
}

fn select(
    wf: WorkflowBuilder,
    noise: TensorContract,
    graph: Graph,
    inputs: Vec<(&str, &str)>,
) -> Result<(WorkflowBuilder, Stage)> {
    let stage = Stage::policy("draw_noise", graph);
    Ok((selection(wf, noise, inputs, "initial_noise")?, stage))
}

fn selection(
    wf: WorkflowBuilder,
    noise: TensorContract,
    inputs: Vec<(&str, &str)>,
    output: &str,
) -> Result<WorkflowBuilder> {
    let draw = invoke("draw_noise", inputs, [("samples", "samples")]);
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
    Ok(wf
        .optional_application_input("seed", "seed", contract("uint64", &[])?, "seed_present")
        .optional_application_input("noise", "noise", noise, "noise_present")
        .step(WorkflowStep::Branch {
            predicate: "noise_present".into(),
            cases: BTreeMap::from([("true".into(), only_noise), ("false".into(), only_seed)]),
            default: None,
            outputs: BTreeMap::from([(
                output.into(),
                WorkflowBranchOutput {
                    cases: BTreeMap::from([
                        ("true".into(), "noise".into()),
                        ("false".into(), "drawn".into()),
                    ]),
                    default: None,
                },
            )]),
        }))
}
pub(super) fn latents(
    mode: NoiseInput,
    limits: GraphLimits,
    latent: [usize; 4],
) -> Result<(WorkflowBuilder, Stage)> {
    let [b, c, h, w] = latent;
    match mode {
        NoiseInput::Supplied | NoiseInput::Edit { .. } | NoiseInput::ImageEdit { .. } => {
            choice(WorkflowBuilder::new(), limits, &latent)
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
            let values = g.ops().philox_samples(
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
