use super::*;

const DECL: &str = r#"
schema_version: v3
default: update
components:
  cache: {graph: graphs/cache.onnx}
programs:
  update:
    inputs:
      codes: {dtype: int8, shape: [3]}
      scales: {dtype: float32, shape: [3]}
      index: {dtype: int64, shape: [1]}
      code: {dtype: int8, shape: [1]}
      scale: {dtype: float32, shape: [1]}
    outputs:
      next_codes: {dtype: int8, shape: [3]}
      next_scales: {dtype: float32, shape: [3]}
    body:
      - invoke:
          component: cache
          inputs: {codes: codes, scales: scales, index: index, code: code, scale: scale}
          outputs: {updated: bytes, factors: weights}
      - emit: {output: next_codes, value: bytes}
      - emit: {output: next_scales, value: weights}
interfaces:
  carry:
    contract: pkg.nxrt.tensor_feedback@1
    programs: {initial: update, advance: update}
    parameters:
      bindings:
        codes: {output: next_codes, graph_default: false, hints: {group: paired}}
        scales: {output: next_scales, graph_default: false, hints: {group: paired}}
"#;

fn cache() -> Result<InferenceSession> {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let index = graph.create_named_value("index", DataType::Int64, static_shape([1]));
    graph.add_input(index);
    for (source, row, target, dtype) in [
        ("codes", "code", "updated", DataType::Int8),
        ("scales", "scale", "factors", DataType::Float32),
    ] {
        let input = graph.create_named_value(source, dtype, static_shape([3]));
        graph.add_input(input);
        let change = graph.create_named_value(row, dtype, static_shape([1]));
        graph.add_input(change);
        let result = graph.create_named_value(target, dtype, static_shape([3]));
        graph.insert_node(Node::new(
            NodeId(0),
            "ScatterElements",
            vec![Some(input), Some(index), Some(change)],
            vec![result],
        ));
        graph.add_output(result);
    }
    Ok(InferenceSession::from_graph(graph)?)
}

fn step(index: i64, code: i8, scale: f32) -> Result<Names<Tensor>> {
    Ok([
        ("index".into(), Tensor::from_i64(&[1], &[index])?),
        (
            "code".into(),
            Tensor::from_raw(DataType::Int8, vec![1], &code.to_ne_bytes())?,
        ),
        ("scale".into(), Tensor::from_f32(&[1], &[scale])?),
    ]
    .into())
}
#[test]
fn indexed_codes_and_scales_advance_together_or_remain_on_the_previous_version() -> Result<()> {
    let session = cache()?;
    let allocator = session.host_tensor_allocator()?;
    let mut rt = ProgramRuntime::bind(
        parse(DECL, Limits::default())?,
        [("graphs/cache.onnx".into(), session)].into(),
        allocator,
    )?;
    let mut sequence = rt.tensor_feedback("carry")?;
    let mut input = step(1, -4, 0.25)?;
    input.insert(
        "codes".into(),
        Tensor::from_raw(DataType::Int8, vec![3], &[2, 3, 4])?,
    );
    input.insert("scales".into(), Tensor::from_f32(&[3], &[1., 1., 1.])?);
    let first = sequence.run(input, BUDGET, &|| false)?;
    assert!(sequence.run(step(3, 9, 8.)?, BUDGET, &|| false).is_err());
    // The update and retained inputs cost 13 + 15 bytes. A 42-byte
    // budget admits either first result but falls one short of the pair.
    let error = sequence
        .run(
            step(0, 7, 3.)?,
            Budget {
                bytes: 42,
                ..BUDGET
            },
            &|| false,
        )
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("byte budget"), "{error:#}");
    let mut partial = step(0, 7, 3.)?;
    partial.insert("scales".into(), Tensor::from_f32(&[3], &[9.; 3])?);
    assert!(sequence.run(partial, BUDGET, &|| false).is_err());
    let next = sequence.run(step(2, 6, 0.5)?, BUDGET, &|| false)?;
    assert_eq!(next.values["next_codes"].try_as_host_bytes()?, [2, 252, 6]);
    assert_eq!(next.values["next_scales"].to_vec_f32(), [1., 0.25, 0.5]);
    assert_eq!(first.values["next_codes"].try_as_host_bytes()?, [2, 252, 4]);
    assert_eq!(first.values["next_scales"].to_vec_f32(), [1., 0.25, 1.]);
    for name in ["next_codes", "next_scales"] {
        assert_ne!(
            first.values[name].device_ptr(),
            next.values[name].device_ptr()
        );
    }
    Ok(())
}
#[test]
fn reject_passthrough_alias_and_unknown_packing_before_preparation() {
    for field in ["kind", "role", "layer"] {
        let source = DECL.replace("group: paired", &format!("group: paired, {field}: 1"));
        let error = parse(&source, Limits::default()).unwrap_err();
        assert!(error.to_string().contains(field), "{error}");
    }
    for (source, why) in [
        (DECL.replace("value: bytes", "value: codes"), "graph result"),
        (
            DECL.replace("value: weights", "value: bytes"),
            "unique successor",
        ),
        (
            DECL.replace("group: paired", "group: paired, aliasing: required"),
            "separate feedback storage",
        ),
        (
            DECL.replace("group: paired", "group: paired, packing: unknown"),
            "packing",
        ),
    ] {
        let err = parse(&source, Limits::default()).unwrap_err();
        assert!(err.to_string().contains(why), "{err}");
    }
}
