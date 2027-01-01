//! Shared authoring for unconditional sampling. The caller owns the schedule,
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

pub(super) fn inputs(
    body: &mut Body,
    draw_noise: &ComponentRef,
    entry: &str,
    steps: i64,
    shape: &[Dim],
    axes: &[(&str, &str, i64)],
) -> Result<Sampling, MetadataError> {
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
    let seeded = entry == "seeded";
    let source = if seeded {
        body.input(
            "seed",
            TensorType {
                dtype: Dtype::Uint64,
                shape: vec![],
            },
        )?
    } else {
        body.input(
            "noise",
            TensorType {
                dtype: Dtype::Float32,
                shape: shape.to_vec(),
            },
        )?
    };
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
