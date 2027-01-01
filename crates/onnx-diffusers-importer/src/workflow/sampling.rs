//! Shared authoring for diffusion sampling. The caller owns the schedule,
//! state transition, result and delivery contract.
use super::*;
use nxrt_metadata::{
    MetadataError,
    program::{
        Constant, Dim, Dtype, Input, Names, Output, Scalar, TensorType,
        builder::{Body, ComponentRef, DocumentBuilder, Value},
    },
};
pub(super) type Components = Names<ComponentRef>;

pub(super) fn index_stage(limits: GraphLimits) -> Result<Stage> {
    let mut index = GraphBuilder::new(limits);
    let iteration = index.input("iteration", DataType::Int64, vec![1usize.into()])?;
    let scalar = index.ops().reshape_to(&iteration, &[])?;
    index.output("step", &scalar)?;

    Ok(Stage::policy("index", index.finish()?))
}

pub(super) fn register(
    doc: &mut DocumentBuilder,
    primary: Stage,
    stages: impl IntoIterator<Item = Stage>,
) -> Result<(ModelAssembly<WeightStore>, Components)> {
    let mut model = ModelAssembly::new(
        primary.name,
        ComponentArtifact::from_graph(primary.graph),
        primary.weights,
    );
    let mut parts = Names::from([(
        primary.name.into(),
        doc.graph(primary.name, &format!("{}.onnx", primary.name))?,
    )]);
    for stage in stages {
        parts.insert(
            stage.name.into(),
            doc.graph(stage.name, &format!("{}.onnx", stage.name))?,
        );
        model = model.component(
            stage.name,
            ComponentArtifact::from_graph(stage.graph),
            stage.weights,
        )?;
    }

    Ok((model, parts))
}

/// A package-local sampling loop shared by the seeded and supplied programs.
/// Geometry checks, noise selection and output conversion stay in the caller.
pub(super) struct SamplingLoop {
    id: &'static str,
    roles: Vec<&'static str>,
}

impl SamplingLoop {
    pub fn define(
        doc: &mut DocumentBuilder,
        id: &'static str,
        stages: &[&Stage],
        state_port: (&str, &str),
        schedule: &str,
        build: impl FnOnce(&mut Body, &Components, &Names<Value>) -> MetaResult<Value>,
    ) -> Result<Self> {
        use nxrt_metadata::program::Formal;
        use nxrt_mobius::assembly::program::tensor_ports;
        let mut components: Names<Formal> = Names::new();
        for stage in stages {
            let (mut inputs, mut outputs) = tensor_ports(&stage.graph, stage.name)?;
            // Graph dimension IDs are local to a graph. Function symbols share
            // one scope, so only actual dataflow may link different graphs.
            for ty in inputs.values_mut().chain(outputs.values_mut()) {
                for dim in &mut ty.shape {
                    if let Dim::Symbol(id) = dim {
                        *id = format!("{}_{}", stage.name, id);
                    }
                }
            }
            components.insert(
                stage.name.into(),
                Formal {
                    inputs,
                    outputs,
                    slots: Names::new(),
                    contract: None,
                },
            );
        }
        let input = |(component, port): (&str, &str)| {
            components
                .get(component)
                .and_then(|c| c.inputs.get(port))
                .cloned()
                .with_context(|| {
                    format!("functions.{id}: bind a declared tensor input for {component}.{port}")
                })
        };
        let state = input(state_port)?;
        let inputs = Names::from([
            ("initial".into(), state.clone()),
            ("rows".into(), input((schedule, "schedule"))?),
            (
                "evaluations".into(),
                TensorType {
                    dtype: Dtype::Int64,
                    shape: vec![],
                },
            ),
            (
                "repeat".into(),
                TensorType {
                    dtype: Dtype::Bool,
                    shape: vec![],
                },
            ),
        ]);

        doc.define(id, components, inputs, |body, parts, args| {
            let result = build(body, parts, args)?;
            Ok(Names::from([("result".into(), (state, result))]))
        })?;
        Ok(Self {
            id,
            roles: stages.iter().map(|stage| stage.name).collect(),
        })
    }
    pub fn call(
        &self,
        body: &mut Body,
        parts: &Components,
        schedule: &Names<Value>,
        repeat: &Value,
        initial: &Value,
    ) -> MetaResult<Value> {
        let mut outputs = body.call(
            self.id,
            self.roles
                .iter()
                .map(|&key| (key.into(), parts[key].clone()))
                .collect(),
            bind([
                ("initial", initial),
                ("repeat", repeat),
                ("rows", &schedule["rows"]),
                ("evaluations", &schedule["evaluations"]),
            ]),
            Names::new(),
        )?;
        Ok(outputs
            .remove("result")
            .expect("declared sampling loop result"))
    }
}

pub(super) struct Sampling {
    pub initial: Value,
    pub grid: Names<Value>,
    pub repeat: Value,
}

pub(super) fn source(body: &mut Body, seeded: bool, shape: &[Dim]) -> Result<Value, MetadataError> {
    if seeded {
        body.input(
            "seed",
            TensorType {
                dtype: Dtype::Uint64,
                shape: vec![],
            },
        )
    } else {
        body.input(
            "noise",
            TensorType {
                dtype: Dtype::Float32,
                shape: shape.to_vec(),
            },
        )
    }
}

pub(super) fn inputs(
    body: &mut Body,
    draw_noise: &ComponentRef,
    entry: &str,
    steps: i64,
    shape: &[Dim],
    axes: &[(&str, &str, i64)],
) -> Result<Sampling, MetadataError> {
    let (steps, repeat) = controls(body, steps)?;
    let seeded = entry == "seeded";
    let source = source(body, seeded, shape)?;
    let mut dimensions = vec![];
    for &(axis, flag, n) in axes {
        let (value, present) = body.optional_input(
            axis,
            TensorType {
                dtype: Dtype::Int64,
                shape: vec![],
            },
            flag,
        )?;
        let default = body.constant(
            &format!("default_{axis}"),
            Constant {
                dtype: Dtype::Int64,
                shape: vec![],
                fill: Scalar::Number(n.into()),
            },
        )?;
        dimensions.push((axis, flag, value, present, default));
    }
    let mut draw = Names::new();
    let mut grid = Names::from([("steps".into(), steps)]);
    for (axis, flag, value, present, default) in dimensions {
        let selected = body.branch(
            &present,
            |_| Ok(bind([("extent", &value)])),
            |_| Ok(bind([("extent", &default)])),
        )?;
        grid.insert(flag.into(), present);
        grid.insert(axis.into(), selected["extent"].clone());
        draw.insert(axis.into(), selected["extent"].clone());
    }
    let initial = if seeded {
        draw.insert("seed".into(), source);
        body.invoke(draw_noise, draw, ["samples".into()])?["samples"].clone()
    } else {
        source
    };

    Ok(Sampling {
        initial,
        grid,
        repeat,
    })
}

pub(super) fn result(shape: Vec<Dim>) -> Output {
    Output {
        dtype: Dtype::Float32,
        shape,
        family: Default::default(),
        optional: false,
        protocol: None,
    }
}

pub(super) fn bind<const N: usize>(ports: [(&str, &Value); N]) -> Names<Value> {
    ports
        .into_iter()
        .map(|(name, value)| (name.into(), value.clone()))
        .collect()
}

pub(super) fn controls(body: &mut Body, steps: i64) -> Result<(Value, Value), MetadataError> {
    let steps = body.input_spec(
        "steps",
        Input {
            dtype: Dtype::Int64,
            shape: vec![],
            default: Some(Scalar::Number(steps.into())),
            present_as: None,
        },
    )?;
    let repeat = body.constant(
        "repeat",
        Constant {
            dtype: Dtype::Bool,
            shape: vec![],
            fill: Scalar::Boolean(true),
        },
    )?;
    Ok((steps, repeat))
}

/// Single-state schedules share the prepare, prediction and update order.
/// The prediction may use any component and any conditioning inputs.
pub(super) fn denoise(
    body: &mut Body,
    parts: &Components,
    schedule: &Names<Value>,
    repeat: &Value,
    initial: &Value,
    predict: impl FnOnce(&mut Body, &Value, &Value) -> Result<Value, MetadataError>,
) -> Result<Value, MetadataError> {
    let rows = &schedule["rows"];
    let final_state = body.repeat_indexed(
        &schedule["evaluations"],
        repeat,
        bind([("state", initial)]),
        |body, carry, index| {
            let step = body.invoke(
                &parts["index"],
                bind([("iteration", index)]),
                ["step".into()],
            )?;
            let index = &step["step"];
            let state = &carry["state"];
            let sample = body.invoke(
                &parts["prepare"],
                bind([("state", state), ("schedule", rows), ("step", index)]),
                ["sample".into(), "timestep".into()],
            )?;

            let estimate = predict(body, &sample["sample"], &sample["timestep"])?;
            let updated = body.invoke(
                &parts["solver"],
                bind([
                    ("state", state),
                    ("estimate", &estimate),
                    ("step", index),
                    ("schedule", rows),
                ]),
                ["next_state".into()],
            )?;
            Ok(bind([("state", &updated["next_state"])]))
        },
    )?;

    Ok(final_state["state"].clone())
}

pub(super) fn initial_noise(
    body: &mut Body,
    parts: &Components,
    seeded: bool,
    source: Value,
) -> Result<Value, MetadataError> {
    if !seeded {
        return Ok(source);
    }
    Ok(body.invoke(
        &parts["draw_noise"],
        bind([("seed", &source)]),
        ["samples".into()],
    )?["samples"]
        .clone())
}

pub(super) fn guidance_input(
    body: &mut Body,
    scale: &serde_json::Number,
) -> Result<Value, MetadataError> {
    body.input_spec(
        "guidance_scale",
        Input {
            dtype: Dtype::Float32,
            shape: vec![],
            default: Some(Scalar::Number(scale.clone())),
            present_as: None,
        },
    )
}

pub(super) fn checked_scale(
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

pub(super) enum Solver {
    Single,
    Midpoint,
    Multistep,
}
type MetaResult<T> = Result<T, MetadataError>;
pub(super) struct Plan {
    pub initial: Value,
    pub schedule: Names<Value>,
    pub repeat: Value,
    pub conditioning: Names<Value>,
    pub scale: Option<Value>,
    pub enabled: Option<Value>,
}
impl Plan {
    pub fn denoise(
        &self,
        body: &mut Body,
        parts: &Components,
        solver: Solver,
        prepare_inputs: Names<Value>,
        predict_noise: impl Fn(&mut Body, Names<Value>) -> MetaResult<Names<Value>>,
    ) -> MetaResult<Value> {
        let mut init = bind([("state", &self.initial)]);
        if matches!(solver, Solver::Midpoint) {
            init.insert("previous".into(), self.initial.clone());
        }
        if matches!(solver, Solver::Multistep) {
            init.extend(bind(
                ["previous", "older", "oldest"].map(|key| (key, &self.initial)),
            ));
        }
        let result = body.repeat_indexed(
            &self.schedule["evaluations"],
            &self.repeat,
            init,
            |b, carry, i| {
                let index = b.invoke(&parts["index"], bind([("iteration", i)]), ["step".into()])?;
                let args = bind([
                    ("state", &carry["state"]),
                    ("step", &index["step"]),
                    ("schedule", &self.schedule["rows"]),
                ]);
                let predict = |b: &mut Body, scale: Option<&Value>| -> MetaResult<Names<Value>> {
                    let prepare = if scale.is_none() && self.enabled.is_some() {
                        "prepare_positive"
                    } else {
                        "prepare"
                    };
                    let mut feeds = self.conditioning.clone();
                    let mut prepare_args = args.clone();
                    prepare_args.extend(prepare_inputs.clone());
                    feeds.extend(b.invoke(
                        &parts[prepare],
                        prepare_args,
                        ["sample".into(), "timestep".into()],
                    )?);
                    let p = predict_noise(b, feeds)?;
                    if let Some(gain) = scale {
                        b.invoke(
                            &parts["guidance"],
                            bind([("prediction", &p["noise_pred"]), ("guidance_scale", gain)]),
                            ["estimate".into()],
                        )
                    } else {
                        Ok(bind([("estimate", &p["noise_pred"])]))
                    }
                };
                let p = if let Some(enabled) = &self.enabled {
                    b.branch(
                        enabled,
                        |b| predict(b, self.scale.as_ref()),
                        |b| predict(b, None),
                    )?
                } else {
                    predict(b, self.scale.as_ref())?
                };
                let mut inputs = args;
                if matches!(solver, Solver::Midpoint) {
                    inputs.extend(bind([
                        ("prediction", &p["estimate"]),
                        ("previous", &carry["previous"]),
                    ]));
                    let y =
                        b.invoke(&parts["solver"], inputs, ["next".into(), "current".into()])?;
                    Ok(bind([("state", &y["next"]), ("previous", &y["current"])]))
                } else {
                    let mut next = Names::new();
                    if matches!(solver, Solver::Multistep) {
                        let mut history = bind([
                            ("step", &index["step"]),
                            ("state", &carry["state"]),
                            ("initial", &self.initial),
                            ("estimate", &p["estimate"]),
                        ]);
                        history.extend(bind(
                            ["previous", "older", "oldest"].map(|key| (key, &carry[key])),
                        ));
                        let corrected = b.invoke(
                            &parts["history"],
                            history,
                            ["base", "corrected", "newest"].map(String::from),
                        )?;
                        inputs.extend(bind([
                            ("state", &corrected["base"]),
                            ("estimate", &corrected["corrected"]),
                        ]));
                        next.extend(bind([
                            ("previous", &corrected["newest"]),
                            ("older", &carry["previous"]),
                            ("oldest", &carry["older"]),
                        ]));
                    } else {
                        inputs.extend(p);
                    }
                    let y = b.invoke(&parts["solver"], inputs, ["next_state".into()])?;
                    next.insert("state".into(), y["next_state"].clone());
                    Ok(next)
                }
            },
        )?;
        Ok(result["state"].clone())
    }
}
