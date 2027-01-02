//! Run each precision independently so one unsupported graph does not mask another.
use super::{elementary_contrib_tensor, strict_test_builder};
use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, static_shape};

fn multi_row_append(dtype: DataType) -> anyhow::Result<()> {
    let build = strict_test_builder()?;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let past = Dim::Symbolic(graph.intern_symbol("past"));
    let total = Dim::Symbolic(graph.intern_symbol("total"));

    let state = |s| vec![Dim::Static(1), Dim::Static(2), s, Dim::Static(1)];
    let q = graph.create_named_value("q", dtype, static_shape([1, 2, 4]));
    let k = graph.create_named_value("k", dtype, static_shape([1, 2, 2]));
    let v = graph.create_named_value("v", dtype, static_shape([1, 2, 2]));
    let pk = graph.create_named_value("pk", dtype, state(past));
    let pv = graph.create_named_value("pv", dtype, state(past));
    let y = graph.create_named_value("y", dtype, static_shape([1, 2, 4]));
    let key = graph.create_named_value("key", dtype, state(total));
    let value = graph.create_named_value("value", dtype, state(total));
    graph.set_inputs(vec![q, k, v, pk, pv]);
    graph.set_outputs(vec![y, key, value]);
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![y, key, value],
    );
    for (name, n) in [("q_num_heads", 4), ("kv_num_heads", 2), ("is_causal", 1)] {
        node.attributes.insert(name.into(), Attribute::Int(n));
    }
    graph.insert_node(node);
    let mut session = build(graph)?;
    let q = elementary_contrib_tensor(dtype, &[1, 2, 4], &[0.; 8])?;
    let k = elementary_contrib_tensor(dtype, &[1, 2, 2], &[1., 2., 3., 4.])?;
    let v = elementary_contrib_tensor(dtype, &[1, 2, 2], &[2., 4., 8., 16.])?;
    for n in [3, 4, 2, 128, 129, 3] {
        let shape = [1, 2, n, 1];
        let pk = elementary_contrib_tensor(dtype, &shape, &vec![5.; 2 * n])?;
        let pv = elementary_contrib_tensor(dtype, &shape, &vec![1.; 2 * n])?;
        let out = session.run(&[("q", &q), ("k", &k), ("v", &v), ("pk", &pk), ("pv", &pv)])?;
        let expected = (0..8)
            .map(|i| (n as f32 + [2., 4., 10., 20.][i / 2]) / (n + 1 + i / 4) as f32)
            .collect::<Vec<_>>();
        if dtype == DataType::Float32 {
            for (i, x) in out[0].to_vec_f32().into_iter().enumerate() {
                let expected = expected[i];
                assert!(
                    (x - expected).abs() < 1e-5,
                    "past={n}, index={i}, {x} vs {expected}"
                );
            }
        } else {
            assert_eq!(
                out[0].as_bytes(),
                elementary_contrib_tensor(dtype, &[1, 2, 4], &expected)?.as_bytes()
            );
        }
        for (y, fill, tail) in [
            (&out[1], 5., [1., 3., 2., 4.]),
            (&out[2], 1., [2., 8., 4., 16.]),
        ] {
            assert_eq!(y.shape, [1, 2, n + 2, 1]);
            assert_eq!(
                y.as_bytes(),
                elementary_contrib_tensor(
                    dtype,
                    &y.shape,
                    &[&vec![fill; n][..], &tail[..2], &vec![fill; n], &tail[2..]].concat()
                )?
                .as_bytes()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn multi_row_append_fp32() -> anyhow::Result<()> {
    multi_row_append(DataType::Float32)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn multi_row_append_fp16() -> anyhow::Result<()> {
    multi_row_append(DataType::Float16)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn multi_row_append_bf16() -> anyhow::Result<()> {
    multi_row_append(DataType::BFloat16)
}

fn dynamic(dtype: DataType) -> anyhow::Result<()> {
    let build = strict_test_builder()?;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let seq = Dim::Symbolic(graph.intern_symbol("keys"));
    let q = graph.create_named_value("q", dtype, static_shape([1, 4, 2, 8]));
    let kv_shape = vec![Dim::Static(1), Dim::Static(2), seq, Dim::Static(8)];
    let k = graph.create_named_value("k", dtype, kv_shape.clone());
    let v = graph.create_named_value("v", dtype, kv_shape);
    let y = graph.create_named_value("y", dtype, static_shape([1, 4, 2, 8]));
    graph.set_inputs(vec![q, k, v]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![y],
    ));
    let mut session = build(graph)?;
    let tensor = elementary_contrib_tensor;
    let query = tensor(dtype, &[1, 4, 2, 8], &[0.; 64])?;
    for keys in [3, 9, 3] {
        let shape = [1, 2, keys, 8];
        let key = tensor(dtype, &shape, &vec![1.; 16 * keys])?;
        let values = (0..16 * keys).map(|i| (i / 8) as f32).collect::<Vec<_>>();
        let value = tensor(dtype, &shape, &values)?;
        let actual = session.run(&[("q", &query), ("k", &key), ("v", &value)])?;
        let expected = (0..64)
            .map(|i| (i / 32 * keys + keys / 2) as f32)
            .collect::<Vec<_>>();
        assert_eq!(
            actual[0].as_bytes(),
            tensor(dtype, &[1, 4, 2, 8], &expected)?.as_bytes()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn dynamic_fp16() -> anyhow::Result<()> {
    dynamic(DataType::Float16)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn dynamic_bf16() -> anyhow::Result<()> {
    dynamic(DataType::BFloat16)
}
