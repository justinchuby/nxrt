//! Append-cache masking for per-query key selection.
use super::{Input, OpBuilder, Result, Value, invalid};
use nxrt_ir::{Attribute, DataType, TensorData};

/// Build causal float32 additive mask `[1, q_len, kv_len]` using append-cache
/// extents (`past_len..kv_len` vs `0..kv_len`) so offset `position_ids` never
/// leak future tokens.
pub(crate) fn causal(
    op: &mut OpBuilder<'_>,
    past_k: &Value,    // [1, H, past_len, D]
    present_k: &Value, // [1, H, kv_len, D]
) -> Result<Value> {
    let length = |op: &mut OpBuilder<'_>, cache: &Value| {
        if let Some(n) = op
            .type_info(cache)?
            .and_then(|ty| ty.shape.get(2))
            .and_then(|d| d.as_const())
        {
            return op.literal_value(Input::I64(n));
        }
        let extent = op.shape_span(cache, 2..3)?;
        op.onnx("Squeeze", &[(&extent).into(), Input::Ints(&[0])], &[])
    };
    let past_len = length(op, past_k)?;
    let kv_len = length(op, present_k)?;
    let q_pos = op.onnx(
        "Range",
        &[(&past_len).into(), (&kv_len).into(), Input::I64(1)],
        &[],
    )?;
    let k_pos = op.onnx(
        "Range",
        &[Input::I64(0), (&kv_len).into(), Input::I64(1)],
        &[],
    )?; // [kv_len]
    let k_pos_3d = op.onnx("Unsqueeze", &[(&k_pos).into(), Input::Ints(&[0, 1])], &[])?; // [1, 1, kv_len]
    let q_pos_3d = op.onnx("Unsqueeze", &[(&q_pos).into(), Input::Ints(&[0, 2])], &[])?; // [1, q_len, 1]
    let keep = op.onnx(
        "LessOrEqual",
        &[(&k_pos_3d).into(), (&q_pos_3d).into()],
        &[],
    )?;
    op.onnx(
        "Where",
        &[
            (&keep).into(),
            Input::F32(0.0),
            Input::F32(f32::NEG_INFINITY),
        ],
        &[],
    )
}

/// Scores and the additive causal mask have identical [1, queries, keys]
/// geometry. Even when TopK includes future keys, their bias stays -inf.
pub(crate) fn select(
    op: &mut OpBuilder<'_>,
    scores: &Value,
    causal: &Value,
    top_k: usize,
) -> Result<Value> {
    let cap = i64::try_from(top_k)
        .map_err(|_| invalid(format!("top_k {top_k} exceeds the INT64 TopK input range")))?;
    let shape = op.shape_span(scores, 0..3)?;
    let count = if let Some(n) = op
        .type_info(scores)?
        .and_then(|ty| ty.shape.get(2))
        .and_then(|d| d.as_const())
    {
        op.literal_value(Input::Ints(&[n.min(cap)]))?
    } else {
        let keys = op.onnx("Gather", &[(&shape).into(), Input::Ints(&[2])], &[])?;
        op.onnx("Min", &[(&keys).into(), Input::Ints(&[cap])], &[])?
    };
    let axis = [("axis", Attribute::Int(-1))];
    let top = op.onnx_multi("TopK", 2, &[scores.into(), (&count).into()], &axis)?;
    let picks = &top[1];
    let selected = op.onnx("GatherElements", &[causal.into(), picks.into()], &axis)?;
    let blocked = op.onnx(
        "ConstantOfShape",
        &[(&shape).into()],
        &[(
            "value",
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                f32::NEG_INFINITY.to_le_bytes().to_vec(),
            )),
        )],
    )?;
    let mask = op.onnx(
        "ScatterElements",
        &[(&blocked).into(), picks.into(), (&selected).into()],
        &axis,
    )?;
    op.onnx("Unsqueeze", &[(&mask).into(), Input::Ints(&[1])], &[])
}

#[test]
fn selected_future_keys_and_unselected_past_keys_stay_blocked() -> Result<()> {
    use crate::builder::{GraphBuilder, Limits};
    use nxrt_ir::static_shape;
    use nxrt_session::{DevicePreference, InferenceSession, Tensor};
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 32,
        max_inline_bytes: 1024,
    });
    let past = graph.input("past", DataType::Float32, static_shape([1, 1, 1, 1]))?;
    let present = graph.input("present", DataType::Float32, static_shape([1, 1, 3, 1]))?;
    let scores = graph.input("scores", DataType::Float32, static_shape([1, 2, 3]))?;
    let mut op = graph.ops();
    let bias = causal(&mut op, &past, &present)?;
    let y = select(&mut op, &scores, &bias, 2)?;
    graph.output("y", &y)?;
    let g = graph.finish()?;
    let top = g
        .nodes()
        .values()
        .find(|node| node.op_type == "TopK")
        .unwrap();
    assert!(g.is_initializer(top.inputs()[1].unwrap()));
    assert!(
        !g.nodes()
            .values()
            .any(|n| matches!(n.op_type.as_str(), "Slice" | "Greater"))
    );
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(g, vec![])
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let past = Tensor::from_f32(&[1, 1, 1, 1], &[0.]).unwrap();
    let present = Tensor::from_f32(&[1, 1, 3, 1], &[0.; 3]).unwrap();
    let scores = Tensor::from_f32(&[1, 2, 3], &[1., 2., 3., 3., 1., 2.]).unwrap();
    let out = session
        .run(&[("past", &past), ("present", &present), ("scores", &scores)])
        .unwrap();
    let blocked = f32::NEG_INFINITY;
    assert_eq!(out[0].to_vec_f32(), [blocked, 0., blocked, 0., blocked, 0.]);
    Ok(())
}
