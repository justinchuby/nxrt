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
