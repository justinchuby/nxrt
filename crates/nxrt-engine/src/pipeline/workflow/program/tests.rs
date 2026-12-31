use super::*;
use nxrt_ir::{Attribute, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
const FORECAST: &str = include_str!("../../../../../../specs/inference/examples/forecast.yaml");
const CLASSIFY: &str = include_str!("../../../../../../specs/inference/examples/classify.yaml");
const BUDGET: Budget = Budget {
    instructions: 100,
    events: 2,
    bytes: 4096,
};

fn graph(op: &str) -> Result<InferenceSession> {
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
    Ok(InferenceSession::from_graph(g)?)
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
