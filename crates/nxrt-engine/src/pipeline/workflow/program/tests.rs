use super::*;
mod completion;
mod generate;
mod host;
mod quantized_feedback;
mod recovery_groups;
use nxrt_ir::{Attribute, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
const FORECAST: &str = include_str!("../../../../../../specs/inference/examples/forecast.yaml");
const CLASSIFY: &str = include_str!("../../../../../../specs/inference/examples/classify.yaml");
const BUDGET: Budget = Budget {
    instructions: 100,
    events: 2,
    bytes: 4096,
};

fn graph(op: &str) -> Result<InferenceSession> {
    Ok(InferenceSession::from_graph(model_graph(op)?)?)
}
fn model_graph(op: &str) -> Result<Graph> {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let f = DataType::Float32;
    let (input, output, shape, out) = match op {
        "Add" => ("frame", "prediction", static_shape([2]), static_shape([2])),
        "ReduceSum" => ("frame", "sum", static_shape([2]), vec![]),
        "MatMul" => ("x", "y", static_shape([1, 16]), static_shape([1, 4])),
        _ => unreachable!(),
    };
    let x = g.create_named_value(input, f, shape);
    g.add_input(x);
    let y = g.create_named_value(output, f, out);
    g.add_output(y);
    let mut inputs = vec![Some(x)];
    if op != "ReduceSum" {
        let dims = if op == "Add" { vec![] } else { vec![16, 4] };
        let w = g.create_named_value(
            "w",
            f,
            dims.iter().copied().map(nxrt_ir::Dim::Static).collect(),
        );
        let data = 1f32.to_le_bytes().repeat(dims.iter().product());
        g.set_initializer(
            w,
            WeightRef::Inline(Arc::new(TensorData::from_raw(f, dims, data))),
        );
        inputs.push(Some(w));
    }
    let mut node = Node::new(NodeId(0), op, inputs, vec![y]);
    if op == "ReduceSum" {
        node.attributes.insert("keepdims".into(), Attribute::Int(0));
    }
    g.insert_node(node);
    Ok(g)
}
fn runtime(text: &str, entries: &[(&str, &str)]) -> Result<ProgramRuntime> {
    let sessions = entries
        .iter()
        .map(|(file, op)| Ok((format!("graphs/{file}.onnx"), graph(op)?)))
        .collect::<Result<Names<_>>>()?;
    let allocator = sessions.values().next().unwrap().host_tensor_allocator()?;
    ProgramRuntime::bind(parse(text, Limits::default())?, sessions, allocator)
}
#[test]
fn renamed_classification() -> Result<()> {
    let mut rt = runtime(CLASSIFY, &[("classifier", "MatMul")])?;
    let sample = || -> Result<Tensor> { Ok(Tensor::from_f32(&[1, 16], &[2.; 16])?) };
    let result = rt.project(
        "classify",
        Names::from([("sample".into(), sample()?)]),
        BUDGET,
        &|| false,
    )?;
    assert_eq!(result.values["confidence"].to_vec_f32(), [32.; 4]);
    assert!(
        rt.project(
            "classify",
            Names::from([("features".into(), sample()?)]),
            BUDGET,
            &|| false
        )
        .is_err()
    );
    Ok(())
}
#[test]
fn finite_model_selects_program_and_projection_by_namespace() -> Result<()> {
    use crate::application::{ApplicationModel, Argument, TensorEntry};
    use nxrt_mobius::{assembly::ModelAssembly, component::ComponentArtifact};
    use nxrt_model_io::{ModelFormat, WeightExport, program};
    let product = ModelAssembly::new(
        "score",
        ComponentArtifact::from_graph(model_graph("MatMul")?),
        Arc::new(nxrt_loader::WeightStore::new()),
    )
    .finish_program(parse(CLASSIFY, Limits::default())?)?;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("classifier");
    program::write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
    let mut direct = ApplicationModel::from_product(
        &product,
        Default::default(),
        Some(TensorEntry::Projection("classify".into())),
    )?;
    drop(product);
    let open = |entry| ApplicationModel::open_tensors(&path, Default::default(), entry);
    assert_eq!(
        direct.describe_json()?,
        open(TensorEntry::Projection("classify".into()))?.describe_json()?
    );
    let sample = Argument::Tensor(Tensor::from_f32(&[1, 16], &[2.; 16])?);
    assert_eq!(
        direct.run([("sample".into(), sample)].into())?["confidence"].to_vec_f32(),
        [32.; 4]
    );
    assert!(open(TensorEntry::Program("classify".into())).is_err());
    for (target, input, output) in [
        (TensorEntry::Program("predict".into()), "features", "scores"),
        (
            TensorEntry::Projection("classify".into()),
            "sample",
            "confidence",
        ),
    ] {
        let mut app = open(target)?;
        assert!(app.io().inputs.contains_key(input));
        assert!(app.io().outputs.contains_key(output));
        let arg = Argument::Tensor(Tensor::from_f32(&[1, 16], &[2.; 16])?);
        let result = app.run([(input.to_owned(), arg)].into())?;
        assert_eq!(result[output].to_vec_f32(), [32.; 4]);
    }
    Ok(())
}
fn forecast() -> Result<ProgramRuntime> {
    runtime(FORECAST, &[("forecast", "Add"), ("summary", "ReduceSum")])
}
fn inputs(n: i64, paused: bool) -> Result<Names<Tensor>> {
    let mut inputs = Names::from([
        ("observation".into(), Tensor::from_f32(&[2], &[1., 2.])?),
        ("horizon".into(), Tensor::from_i64(&[], &[n])?),
    ]);
    if paused {
        inputs.insert(
            "paused".into(),
            Tensor::from_raw(DataType::Bool, vec![], &[1])?,
        );
    }
    Ok(inputs)
}
#[test]
fn forecast_runs_summary_once_on_every_path() -> Result<()> {
    let mut rt = forecast()?;
    for strategy in [Strategy::Reference, Strategy::Automatic] {
        rt.set_strategy(strategy);
        for (n, paused) in [(2, false), (2, true), (0, false)] {
            let result = rt.run("forecast", inputs(n, paused)?, BUDGET, &|| false)?;
            let active = n != 0 && !paused;
            assert_eq!(result.invocations, [if active { 2 } else { 0 }, 1]);
            assert_eq!(
                result.values["score"].to_vec_f32(),
                [if active { 7. } else { 3. }]
            );
            if active {
                assert_eq!(
                    result
                        .events
                        .iter()
                        .map(|(name, t)| {
                            assert_eq!(name, "series");
                            t.to_vec_f32()
                        })
                        .collect::<Vec<_>>(),
                    [[2., 3.], [3., 4.]]
                );
            } else {
                assert!(result.events.is_empty());
            }
        }
    }
    Ok(())
}
#[test]
fn cancelled_or_over_budget_turns_leave_no_publication() -> Result<()> {
    let mut rt = forecast()?;
    for (n, budget, reason) in [
        (-1, BUDGET, "nonnegative"),
        (3, BUDGET, "event budget"),
        (101, BUDGET, "loop limit"),
        (2, Budget { bytes: 8, ..BUDGET }, "byte budget"),
    ] {
        let e = rt
            .run("forecast", inputs(n, false)?, budget, &|| false)
            .err()
            .unwrap();
        assert!(format!("{e:#}").contains(reason), "{e:#}");
    }
    let polls = std::cell::Cell::new(0);
    assert!(
        rt.run("forecast", inputs(2, false)?, BUDGET, &|| {
            polls.set(polls.get() + 1);
            polls.get() > 7
        })
        .is_err()
    );
    let retry = rt.run("forecast", inputs(2, false)?, BUDGET, &|| false)?;
    assert_eq!(retry.events.len(), 2);
    Ok(())
}

#[test]
fn append_checks_the_final_extent_and_handles_empty_initial_values() -> Result<()> {
    let source = r#"
schema_version: v3
programs:
  collect:
    inputs:
      x: {dtype: float32, shape: [2, 1]}
      n: {dtype: int64, shape: []}
    constants:
      empty: {dtype: float32, shape: [2, 0], fill: 0}
    outputs:
      rows: {dtype: float32, shape: [2, width]}
    body:
      - emit: {output: rows, value: empty}
      - loop:
          limit: n
          while: true
          body:
            - emit: {output: rows, value: x, mode: append, axis: 1}
"#;
    let allocator = graph("Add")?.host_tensor_allocator()?;
    let run = |source: &str, n: i64| -> Result<Committed> {
        let mut runtime = ProgramRuntime::bind(
            parse(source, Limits::default())?,
            Names::new(),
            allocator.clone(),
        )?;
        runtime.run(
            "collect",
            Names::from([
                ("n".into(), Tensor::from_i64(&[], &[n])?),
                ("x".into(), Tensor::from_f32(&[2, 1], &[1., 2.])?),
            ]),
            BUDGET,
            &|| false,
        )
    };
    assert_eq!(run(source, 0)?.values["rows"].shape, [2, 0]);
    let fixed = source.replace("width", "2");
    assert_eq!(
        run(&fixed, 2)?.values["rows"].to_vec_f32(),
        [1., 1., 2., 2.]
    );
    assert!(run(&fixed, 1).is_err());
    let first = source.replace(
        "- emit: {output: rows, value: empty}",
        "- emit: {output: rows, value: x, mode: append, axis: 1}",
    );
    assert_eq!(run(&first, 0)?.values["rows"].to_vec_f32(), [1., 2.]);
    Ok(())
}

#[test]
fn offline_forecast_uses_the_same_program_as_direct_preparation() -> Result<()> {
    use nxrt_mobius::{assembly::ModelAssembly, component::ComponentArtifact};
    use nxrt_model_io::{ModelFormat, WeightExport, program};
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let product = ModelAssembly::new(
        "model",
        ComponentArtifact::from_graph(model_graph("Add")?),
        weights.clone(),
    )
    .component(
        "summarize",
        ComponentArtifact::from_graph(model_graph("ReduceSum")?),
        weights,
    )?
    .finish_program(parse(FORECAST, Limits::default())?)?;
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("selection");
    program::write(&product, &dir, ModelFormat::Binary, WeightExport::External)?;
    let reopened = program::open(
        &dir,
        "model",
        Limits::default(),
        &nxrt_loader::OnnxLoadLimits::default(),
    )?;
    let resources = nxrt_session::ExecutionProviderOrder::new(Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::new()?,
    ))
    .into();
    for model in [&product, &reopened] {
        let mut rt = ProgramRuntime::from_product(
            model,
            &["forecast"],
            &resources,
            &Names::new(),
            Names::new(),
            HostTensorAllocator::standalone(),
        )?;
        let out = rt.run("forecast", inputs(2, false)?, BUDGET, &|| false)?;
        assert_eq!(out.values["score"].to_vec_f32(), [7.]);
        assert_eq!(out.events[1].1.to_vec_f32(), [3., 4.]);
    }
    Ok(())
}

#[test]
fn graph_owned_default_survives_overrides_and_reload() -> Result<()> {
    use nxrt_mobius::{
        assembly::{
            ModelAssembly,
            program::{direct_program, initializer_entry},
        },
        component::ComponentArtifact,
    };
    use nxrt_model_io::{ModelFormat, WeightExport, program};
    let mut g = Graph::new();
    g.ir_version = Some(10);
    g.set_opset_import(String::new(), 17);
    let d = DataType::Float32;
    let x = g.create_named_value("x", d, static_shape([2]));
    let prior = g.create_named_value("prior", d, static_shape([2]));
    let y = g.create_named_value("y", d, static_shape([2]));
    g.add_input(x);
    g.add_input(prior);
    g.set_initializer(
        prior,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            d,
            vec![2],
            [10f32, 20.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ))),
    );
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(prior)],
        vec![y],
    ));
    g.add_output(y);
    let mut doc = direct_program("next", "core", "model.onnx", &g)?;
    assert!(initializer_entry(&mut doc, &g, "next", "init", &["x".to_owned()].into()).is_err());
    initializer_entry(&mut doc, &g, "next", "init", &["prior".to_owned()].into())?;
    let feedback = feedback::Feedback {
        bindings: Names::from([(
            "prior".into(),
            feedback::Binding {
                output: "y".into(),
                initial: feedback::Initial::GraphDefault,
                hints: Default::default(),
            },
        )]),
    };
    doc.interfaces
        .insert("carry".into(), feedback.interface("init", "next")?);
    let product = ModelAssembly::new(
        "core",
        ComponentArtifact::from_graph(g),
        Arc::new(nxrt_loader::WeightStore::new()),
    )
    .finish_program(doc.check(Limits::default())?)?;
    let tmp = tempfile::tempdir()?;
    let file = tmp.path().join("test.nxrtpackage");
    program::write(&product, &file, ModelFormat::Binary, WeightExport::External)?;
    let mut model = crate::application::ApplicationModel::open(&file, Default::default())?;
    assert_eq!(model.io().inputs.len(), 1);
    let args = || -> Result<_> {
        Ok([(
            "x".into(),
            crate::application::Argument::Tensor(Tensor::from_f32(&[2], &[1., 2.])?),
        )]
        .into())
    };
    assert!(model.run(Default::default()).is_err());
    for _ in 0..2 {
        assert_eq!(model.run(args()?)?["y"].to_vec_f32(), [11., 22.]);
    }
    let other = program::open(
        &file,
        "core",
        Limits::default(),
        &nxrt_loader::OnnxLoadLimits::default(),
    )?;
    let resources = nxrt_session::ExecutionProviderOrder::new(Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::new()?,
    ))
    .into();
    for p in [&product, &other] {
        let mut rt = ProgramRuntime::from_product(
            p,
            &["init", "next"],
            &resources,
            &Names::new(),
            Names::new(),
            HostTensorAllocator::standalone(),
        )?;
        let inputs = || -> Result<_> {
            Ok(Names::from([(
                "x".into(),
                Tensor::from_f32(&[2], &[1., 2.])?,
            )]))
        };
        {
            let mut sequence = rt.tensor_feedback("carry")?;
            let first = sequence.run(inputs()?, BUDGET, &|| false)?;
            assert_eq!(first.values["y"].to_vec_f32(), [11., 22.]);
            let polls = std::cell::Cell::new(0);
            assert!(
                sequence
                    .run(inputs()?, BUDGET, &|| {
                        polls.set(polls.get() + 1);
                        polls.get() == 4
                    })
                    .is_err()
            );
            assert_eq!(polls.get(), 4);
            assert!(
                sequence
                    .run(inputs()?, Budget { bytes: 1, ..BUDGET }, &|| false)
                    .is_err()
            );
            let mut collision = inputs()?;
            collision.insert("prior".into(), Tensor::from_f32(&[2], &[0., 0.])?);
            assert!(sequence.run(collision, BUDGET, &|| false).is_err());
            let next = sequence.run(inputs()?, BUDGET, &|| false)?;
            assert_eq!(next.values["y"].to_vec_f32(), [12., 24.]);
            assert_eq!(first.values["y"].to_vec_f32(), [11., 22.]);
        }
        assert_eq!(
            rt.tensor_feedback("carry")?
                .run(inputs()?, BUDGET, &|| false)?
                .values["y"]
                .to_vec_f32(),
            [11., 22.]
        );
        for (key, expected) in [
            ("init", [11., 22.]),
            ("next", [4., 6.]),
            ("init", [11., 22.]),
        ] {
            let mut inputs = Names::from([("x".into(), Tensor::from_f32(&[2], &[1., 2.])?)]);
            if key == "next" {
                inputs.insert("prior".into(), Tensor::from_f32(&[2], &[3., 4.])?);
            }
            assert_eq!(
                rt.run(key, inputs, BUDGET, &|| false)?.values["y"].to_vec_f32(),
                expected
            );
        }
    }
    Ok(())
}
#[cfg(test)]
mod grid_tests {
    use super::*;
    use crate::application::{Argument, Binding, ForecastLimits, GridForecast};
    use nxrt_metadata::{
        application::{ApplicationProgram, Transform},
        schema::{FieldSource, GridField, GridOrigin, GridTarget, GridTransform},
    };
    fn declaration() -> ApplicationProgram {
        ApplicationProgram {
            inputs: [
                ("fields".into(), Binding::Fields),
                ("clock".into(), Binding::FirstTimestamp),
                ("forcing".into(), Binding::ExternalFeatures),
                ("samples".into(), Binding::RandomSamples),
                (
                    "horizon".into(),
                    Binding::Iterations {
                        default: 2,
                        minimum: 1,
                        maximum: Some(8),
                    },
                ),
                (
                    "ensemble".into(),
                    Binding::Replicas {
                        default: 2,
                        minimum: 1,
                        maximum: None,
                    },
                ),
                ("random".into(), Binding::Seed { default: 1 }),
                ("select".into(), Binding::OutputSelection),
                ("final".into(), Binding::FinalOnly { default: false }),
            ]
            .into(),
            transform: Transform::RegularGrid(GridTransform {
                height: 1,
                width: 1,
                history: 1,
                pressure_levels_hpa: vec![],
                noise_channels: 1,
                step_seconds: 3600,
                inputs: vec![
                    GridField {
                        name: "field".into(),
                        source: FieldSource::History,
                        mean: vec![0.],
                        scale: vec![1.],
                        fill: None,
                    },
                    GridField {
                        name: "year".into(),
                        source: FieldSource::YearCos,
                        mean: vec![0.],
                        scale: vec![1.],
                        fill: None,
                    },
                ],
                targets: vec![GridTarget {
                    name: "field".into(),
                    origin: GridOrigin::Latest,
                    scale: vec![1.],
                }],
                grid_port: "plane".into(),
                global_port: "context".into(),
                noise_port: "noise".into(),
                prediction_port: "delta".into(),
            }),
        }
    }
    fn fields() -> Result<crate::application::Inputs> {
        Ok([
            (
                "fields".into(),
                Argument::Fields(
                    [("field".into(), Tensor::from_f32(&[1, 1, 1, 1], &[3.])?)].into(),
                ),
            ),
            (
                "clock".into(),
                Argument::Tensor(Tensor::from_i64(&[1], &[1700000000])?),
            ),
        ]
        .into())
    }
    #[test]
    fn physical_grid_binds_public_step_and_commits_whole_request() -> Result<()> {
        use nxrt_ir::Dim::{Static, Symbolic};
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let b = Symbolic(g.intern_symbol("batch"));
        let one = Static(1);
        let f = DataType::Float32;
        let x = g.create_named_value("plane", f, vec![b, Static(3), one, one]);
        let context = g.create_named_value("context", f, vec![b, Static(2)]);
        let noise = g.create_named_value("noise", f, vec![b, one]);
        for input in [x, context, noise] {
            g.add_input(input);
        }
        let y = g.create_named_value("delta", f, vec![b, one, one, one]);
        g.add_output(y);
        let ix = g.create_named_value("index", DataType::Int64, vec![one]);
        g.set_initializer(
            ix,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                vec![0; 8],
            ))),
        );
        let mut node = Node::new(NodeId(0), "Gather", vec![Some(x), Some(ix)], vec![y]);
        node.attributes.insert("axis".into(), Attribute::Int(1));
        g.insert_node(node);
        let mut doc =
            nxrt_mobius::assembly::program::direct_program("step", "graph", "grid.onnx", &g)?;
        doc.interfaces.insert(
            "physical".into(),
            declaration()
                .interface("step")
                .map_err(anyhow::Error::msg)?,
        );
        let mut invalid = doc.clone();
        invalid
            .programs
            .get_mut("step")
            .unwrap()
            .inputs
            .get_mut("noise")
            .unwrap()
            .shape[1] = Dim::Fixed(7);
        assert!(
            invalid
                .check(Limits::default())
                .unwrap_err()
                .to_string()
                .contains("noise")
        );
        use nxrt_mobius::{assembly::ModelAssembly, component::ComponentArtifact};
        use nxrt_model_io::{ModelFormat, WeightExport, program};
        let folder = tempfile::tempdir()?;
        let mut required = doc.clone();
        required.interfaces.get_mut("physical").unwrap().requirement = Requirement::Required;
        let required = required.check(Limits::default())?;
        let build = || {
            ModelAssembly::new(
                "graph",
                ComponentArtifact::from_graph(g.clone()),
                Arc::new(nxrt_loader::WeightStore::new()),
            )
        };
        assert!(build().finish_program(required.clone()).is_err());
        let admitted = build().finish_program_in(required, &NativeDrivers)?;
        assert!(admitted.metadata().unwrap().interfaces()["physical"].is_ok());
        let archive = folder.path().join("required.nxrtpackage");
        program::write(
            &admitted,
            &archive,
            ModelFormat::Binary,
            WeightExport::External,
        )?;
        let unavailable = program::open(&archive, "graph", Limits::default(), &Default::default())
            .err()
            .unwrap();
        assert!(format!("{unavailable:#}").contains(nxrt_metadata::application::REGULAR_GRID));
        let mut model = crate::application::ApplicationModel::open(&archive, Default::default())?;
        assert_eq!(
            model.run(fields()?)?["field"].to_vec_f32(),
            [6., 6., 12., 12.]
        );
        let product = ModelAssembly::new(
            "graph",
            ComponentArtifact::from_graph(g),
            Arc::new(nxrt_loader::WeightStore::new()),
        )
        .finish_program(doc.check(Limits::default())?)?;
        let passive = product.metadata().unwrap();
        assert!(passive.program("step").is_ok());
        assert!(matches!(
            passive.interfaces()["physical"],
            Err(Issue::Unavailable(_))
        ));
        let file = folder.path().join("grid.nxrtpackage");
        program::write(&product, &file, ModelFormat::Binary, WeightExport::External)?;
        let mut model = crate::application::ApplicationModel::open(&file, Default::default())?;
        assert!(model.io().inputs.contains_key("ensemble"));
        assert_eq!(
            model.run(fields()?)?["field"].to_vec_f32(),
            [6., 6., 12., 12.]
        );
        let opened = program::open(&file, "graph", Limits::default(), &Default::default())?;
        let resources = nxrt_session::ExecutionProviderOrder::new(Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::new()?,
        ))
        .into();
        let mut rt = ProgramRuntime::from_product(
            &opened,
            &["step"],
            &resources,
            &Names::new(),
            Names::new(),
            HostTensorAllocator::standalone(),
        )?;
        drop(opened);
        let mut app = GridForecast::bind(&mut rt, "physical")?;
        assert!(app.io().inputs.contains_key("ensemble"));
        let limits = ForecastLimits {
            steps: 2,
            rows: 2,
            output_bytes: 16,
            step: BUDGET,
        };
        for low in [
            ForecastLimits { steps: 1, ..limits },
            ForecastLimits { rows: 1, ..limits },
            ForecastLimits {
                output_bytes: 15,
                ..limits
            },
        ] {
            assert!(app.run(fields()?, low, &|| false).is_err());
        }
        let polls = std::cell::Cell::new(0);
        assert!(
            app.run(fields()?, limits, &|| {
                polls.set(polls.get() + 1);
                polls.get() > 6
            })
            .is_err()
        );
        let output = app.run(fields()?, limits, &|| false)?;
        assert_eq!(output["field"].shape, [2, 1, 2, 1, 1]);
        assert_eq!(output["field"].to_vec_f32(), [6., 6., 12., 12.]);
        let mut args = fields()?;
        args.insert("final".into(), Argument::Flag(true));
        let last = app.run(
            args,
            ForecastLimits {
                output_bytes: 8,
                ..limits
            },
            &|| false,
        )?;
        assert_eq!(last["field"].to_vec_f32(), [12., 12.]);
        Ok(())
    }
}
mod publication;

#[test]
fn application_placement_commits_only_reachable_sessions_and_retains_the_run() -> Result<()> {
    use crate::{
        ProcessorAllocationScope,
        application::{ApplicationModel, TensorEntry},
        native_decode::{HostPlacement, HostPlacementRun},
    };
    use nxrt_mobius::{assembly::ModelAssembly, component::ComponentArtifact};
    use nxrt_model_io::{ModelFormat, WeightExport, program};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    #[derive(Debug, Clone)]
    struct Policy {
        live: Arc<AtomicUsize>,
        reject: bool,
    }
    struct Run(Policy);
    impl Drop for Run {
        fn drop(&mut self) {
            self.0.live.fetch_sub(1, SeqCst);
        }
    }
    impl HostPlacement for Policy {
        fn validate_components(&self, names: &[&str]) -> Result<()> {
            ensure!(
                names.contains(&"score") && names.contains(&"unused"),
                "validate the entire registry"
            );
            Ok(())
        }
        fn for_component(
            &self,
            id: &str,
            _: &ProcessorAllocationScope,
        ) -> Result<Option<Arc<dyn HostPlacement>>> {
            ensure!(id == "score", "must not prepare sibling {id}");
            Ok(Some(Arc::new(self.clone())))
        }
        fn attach(
            &self,
            cpu: Arc<dyn nxrt_ep_api::ExecutionProvider>,
        ) -> Result<(
            Arc<dyn nxrt_ep_api::ExecutionProvider>,
            Box<dyn HostPlacementRun>,
        )> {
            self.live.fetch_add(1, SeqCst);
            Ok((cpu, Box::new(Run(self.clone()))))
        }
    }
    impl HostPlacementRun for Run {
        fn commit(&self, g: &Graph, _: &ProcessorAllocationScope) -> Result<()> {
            ensure!(g.num_nodes() > 0, "expected a prepared graph");
            ensure!(!self.0.reject, "test placement refused");
            Ok(())
        }
        fn component_provider_name(&self) -> Option<&str> {
            Some("test CPU")
        }
        fn has_prefill_work(&self, _: &Graph, _: std::num::NonZeroUsize) -> Result<bool> {
            Ok(false)
        }
        fn worker_policy(&self) -> Arc<dyn HostPlacement> {
            Arc::new(self.0.clone())
        }
    }
    let mut doc = parse(CLASSIFY, Limits::default())?.document().clone();
    doc.components.insert(
        "unused".into(),
        Component::Graph {
            graph: "unused.onnx".into(),
            slots: Default::default(),
        },
    );
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let product = ModelAssembly::new(
        "score",
        ComponentArtifact::from_graph(model_graph("MatMul")?),
        weights.clone(),
    )
    .component(
        "unused",
        ComponentArtifact::from_graph(model_graph("Add")?),
        weights,
    )?
    .finish_program(doc.check(Limits::default())?)?;
    let live = Arc::new(AtomicUsize::new(0));
    let config = |reject| crate::EngineConfig {
        host_placement: Some(Arc::new(Policy {
            live: live.clone(),
            reject,
        })),
        ..Default::default()
    };
    let entry = || TensorEntry::Program("predict".into());
    let err = ApplicationModel::from_product(&product, config(true), Some(entry()))
        .err()
        .unwrap();
    assert!(
        format!("{err:#}").contains("test placement refused"),
        "{err:#}"
    );
    assert_eq!(live.load(SeqCst), 0);
    let direct = ApplicationModel::from_product(&product, config(false), Some(entry()))?;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("routed");
    program::write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
    let reopened = ApplicationModel::open_tensors(&path, config(false), entry())?;
    assert_eq!(live.load(SeqCst), 2);
    assert_eq!(
        reopened.program_providers()?,
        Names::from([("score".into(), "test CPU".into())])
    );
    drop(direct);
    assert_eq!(live.load(SeqCst), 1);
    drop(reopened);
    assert_eq!(live.load(SeqCst), 0);
    Ok(())
}

#[test]
#[ignore = "set NXRT_TEST_PLUGIN_PATH to the native CPU plugin library"]
fn routed_classifier_executes_with_exclusive_native_provider() -> Result<()> {
    use crate::application::{ApplicationModel, Argument, TensorEntry};
    use crate::native_decode::{WorkflowPlugin, WorkflowPlugins};
    use nxrt_ep_api::abi::{NativePluginSpec, PluginPlacement};
    use nxrt_mobius::{assembly::ModelAssembly, component::ComponentArtifact};
    let product = ModelAssembly::new(
        "score",
        ComponentArtifact::from_graph(model_graph("MatMul")?),
        Arc::new(nxrt_loader::WeightStore::new()),
    )
    .finish_program(parse(CLASSIFY, Limits::default())?)?;
    let path = std::env::var_os("NXRT_TEST_PLUGIN_PATH")
        .context("set NXRT_TEST_PLUGIN_PATH to the trusted CPU plugin library")?;
    let spec = NativePluginSpec::host(
        path.into(),
        None,
        "cpu_ep",
        "cpu",
        Default::default(),
        PluginPlacement::Exclusive,
    )?;
    let routes = WorkflowPlugins {
        default: None,
        components: Names::from([("score".into(), WorkflowPlugin::new(spec, vec![])?)]),
    };
    let config = crate::EngineConfig {
        host_placement: Some(Arc::new(routes)),
        ..Default::default()
    };
    let mut model = ApplicationModel::from_product(
        &product,
        config,
        Some(TensorEntry::Projection("classify".into())),
    )?;
    assert_eq!(model.program_providers()?["score"], "cpu_ep");
    let input = Argument::Tensor(Tensor::from_f32(&[1, 16], &[2.; 16])?);
    let result = model.run([("sample".into(), input)].into())?;
    assert_eq!(result["confidence"].to_vec_f32(), [32.; 4]);
    Ok(())
}

mod plugin_graph;

#[test]
fn transient_phase_fits_live_set_without_changing_shared_session_policy() -> Result<()> {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{AllocationRegistry, LeaseLedger, MemoryLedger};

    // Thirty-two 128 KiB activations exceed this authority's 1 MiB budget
    // when kept resident, but a single input/output pair fits comfortably.
    let build = || -> Result<ProgramRuntime> {
        let manager = AllocationRegistry::new()?;
        let memory = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1 << 20,
            0,
        )));
        let domain = CpuBufferMemory::governed(&manager, memory)?;
        let cpu = CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default().with_buffer_memory(domain)?,
        )?;
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        // A static graph allocates its buffers as part of session creation.
        let rows = g.intern_symbol("rows");
        let shape = vec![nxrt_ir::Dim::Symbolic(rows), nxrt_ir::Dim::Static(256)];
        let mut x = g.create_named_value("x", DataType::Float32, shape.clone());
        g.add_input(x);
        for i in 0..32 {
            let y = if i == 31 {
                g.create_named_value("y", DataType::Float32, shape.clone())
            } else {
                g.create_value(DataType::Float32, shape.clone())
            };
            g.insert_node(Node::new(NodeId(i), "Softmax", vec![Some(x)], vec![y]));
            x = y;
        }
        g.add_output(x);
        let session = InferenceSession::from_graph_with_provider(
            g,
            Arc::new(nxrt_loader::WeightStore::new()),
            std::path::Path::new("."),
            Arc::new(cpu),
            None,
        )?;
        let allocator = session.host_tensor_allocator()?;
        let source = r#"
schema_version: v3
components:
  first: {graph: model.onnx}
  alias: {graph: model.onnx}
programs:
  phase:
    inputs: {x: {dtype: float32, shape: [rows, 256]}}
    outputs: {y: {dtype: float32, shape: [rows, 256]}}
    body:
      - invoke: {component: first, inputs: {x: x}, outputs: {y: result}}
      - emit: {output: y, value: result}
  shared:
    inputs: {x: {dtype: float32, shape: [rows, 256]}}
    outputs: {y: {dtype: float32, shape: [rows, 256]}}
    body:
      - invoke: {component: alias, inputs: {x: x}, outputs: {y: result}}
      - emit: {output: y, value: result}
  independent:
    inputs: {x: {dtype: float32, shape: [rows, 256]}}
    outputs: {y: {dtype: float32, shape: [rows, 256]}}
    body:
      - emit: {output: y, value: x}
"#;
        ProgramRuntime::bind(
            parse(source, Limits::default())?,
            Names::from([("model.onnx".into(), session)]),
            allocator,
        )
    };
    let run = |runtime: &mut ProgramRuntime, rows: usize| -> Result<_> {
        let x = Tensor::from_f32(&[rows, 256], &vec![0.; rows * 256])?;
        runtime.run(
            "phase",
            Names::from([("x".into(), x)]),
            Budget {
                bytes: 1 << 20,
                ..BUDGET
            },
            &|| false,
        )
    };
    let mut isolated = build()?;
    isolated.stream_phase_activations("phase", "independent")?;
    for rows in [64, 128, 64] {
        let output = run(&mut isolated, rows)?;
        assert_eq!(output.values["y"].to_vec_f32(), vec![1. / 256.; rows * 256]);
    }
    let mut shared = build()?;
    shared.stream_phase_activations("phase", "shared")?;
    let Err(error) = run(&mut shared, 128) else {
        anyhow::bail!("expected the shared session to keep resident activations")
    };
    assert!(format!("{error:#}").contains("cannot reserve"), "{error:#}");
    Ok(())
}
