mod attention_window_native;
mod compression_groups_native;
mod conditioned_ngram_native;
mod embedding_span_native;
mod gated_delta_core_native;
mod gated_delta_mixer_native;
mod grouped_projection_native;
mod grouped_selection_native;
mod indexed_sparse_attention_native;
mod ngram_lookup_native;
mod pooled_key_indexer_native;
mod rank_to_physical_native;
mod routed_with_shared_native;
mod shortconv_modules_native;
mod stream_residual_native;

#[path = "../support/quality.rs"]
mod quality;

#[test]
fn graph_quality_flags_redundancy_without_conflating_equal_shapes_and_values() {
    use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};

    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 2]));
    g.add_input(x);
    let shape = g.create_value(DataType::Int64, static_shape([2]));
    g.set_initializer(
        shape,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![2], 2i64.to_le_bytes().repeat(2)).into(),
        ),
    );
    let emit =
        |g: &mut Graph, op: &str, inputs: Vec<_>, attr: Option<(&str, Attribute)>, public: bool| {
            let y = if op == "Shape" {
                g.create_value(DataType::Int64, static_shape([2]))
            } else {
                g.create_value(DataType::Float32, static_shape([2, 2]))
            };
            let mut node = Node::new(
                NodeId(0),
                op,
                inputs.into_iter().map(Some).collect(),
                vec![y],
            );
            if let Some((key, value)) = attr {
                node.attributes.insert(key.into(), value);
            }
            g.insert_node(node);
            if public {
                g.add_output(y);
            }
            y
        };
    // Square matrices still need a real transpose. An exported sigmoid is
    // observable, and two random draws must remain independent.
    emit(
        &mut g,
        "Transpose",
        vec![x],
        Some(("perm", Attribute::Ints(vec![1, 0]))),
        true,
    );
    let exposed = emit(&mut g, "Sigmoid", vec![x], None, true);
    emit(&mut g, "Mul", vec![exposed, x], None, true);
    for _ in 0..2 {
        emit(&mut g, "RandomNormalLike", vec![x], None, true);
    }
    let mut issues = vec![];
    quality::inspect(&g, &mut issues, false);
    assert!(issues.is_empty(), "{issues:?}");

    emit(&mut g, "Neg", vec![x], None, false);
    emit(
        &mut g,
        "Cast",
        vec![x],
        Some(("to", Attribute::Int(i64::from(DataType::Float32.to_onnx())))),
        true,
    );
    emit(
        &mut g,
        "Transpose",
        vec![x],
        Some(("perm", Attribute::Ints(vec![0, 1]))),
        true,
    );
    for op in ["Expand", "Reshape"] {
        emit(&mut g, op, vec![x, shape], None, true);
    }
    emit(&mut g, "Shape", vec![x], None, true);
    let y = emit(&mut g, "Sigmoid", vec![x], None, false);
    emit(&mut g, "Mul", vec![x, y], None, true);
    let z = emit(&mut g, "Softplus", vec![x], None, false);
    let z = emit(&mut g, "Tanh", vec![z], None, false);
    emit(&mut g, "Mul", vec![z, x], None, true);
    g.validate().unwrap();
    quality::inspect(&g, &mut issues, false);
    for message in [
        "no path",
        "common expression",
        "same dtype",
        "identity Transpose",
        "Expand: reuse",
        "Reshape: reuse",
        "static Shape",
        "with Swish",
        "with Mish",
    ] {
        assert!(
            issues.iter().any(|s| s.contains(message)),
            "missing {message}: {issues:?}"
        );
    }
}
