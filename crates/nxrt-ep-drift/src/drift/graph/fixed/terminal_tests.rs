//! Exercise products, reductions, scans and normalizations as observable consumers
//! of the same private result. No matcher can remove their output ports.
use super::*;
use nxrt_ir::{Attribute, TensorData, static_shape};

const OPS: &[&str] = &[
    "ReduceSum",
    "ReduceProd",
    "ReduceMean",
    "ReduceMin",
    "ReduceMax",
    "ReduceSumSquare",
    "ReduceL2",
    "GlobalAveragePool",
    "CumSum",
    "CumProd",
    "Softmax",
    "LayerNormalization",
    "RMSNormalization",
    "MatMul",
    "Gemm",
];

fn literal(g: &mut Graph, ty: DataType, dims: Vec<usize>, raw: Vec<u8>) -> ValueId {
    let id = g.create_value(ty, static_shape(dims.iter().copied()));
    g.set_initializer(
        id,
        WeightRef::Inline(TensorData::from_raw(ty, dims, raw).into()),
    );
    id
}

fn append(g: &mut Graph, x: ValueId, op: &str) -> NodeId {
    let mut inputs = vec![Some(x)];
    let mut shape = [1, 2, 3, 5];
    if matches!(op, "MatMul" | "Gemm") {
        shape[3] = 2;
        let (dims, weights) = if op == "MatMul" {
            (
                vec![5, 2],
                (0..5).flat_map(|i| [i as f32, 1.]).collect::<Vec<_>>(),
            )
        } else {
            (vec![2, 5], vec![0., 1., 2., 3., 4., 1., 1., 1., 1., 1.])
        };
        inputs.push(Some(literal(
            g,
            DataType::Float32,
            dims,
            weights.into_iter().flat_map(f32::to_le_bytes).collect(),
        )));
        if op == "Gemm" {
            inputs.push(Some(literal(
                g,
                DataType::Float32,
                vec![2],
                [0.25f32, -0.5]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )));
        }
    } else if op.starts_with("Reduce") || op.starts_with("Cum") {
        let dims = if op.starts_with("Reduce") {
            shape[3] = 1;
            vec![1]
        } else {
            vec![]
        };
        inputs.push(Some(literal(
            g,
            DataType::Int64,
            dims,
            (-1i64).to_le_bytes().to_vec(),
        )));
    } else if op == "GlobalAveragePool" {
        shape = [1, 2, 1, 1];
    } else if op.ends_with("Normalization") {
        inputs.push(Some(literal(
            g,
            DataType::Float32,
            vec![5],
            1.5f32.to_le_bytes().repeat(5),
        )));
        if op == "LayerNormalization" {
            inputs.push(Some(literal(
                g,
                DataType::Float32,
                vec![5],
                0.25f32.to_le_bytes().repeat(5),
            )));
        }
    }
    let out = g.create_value(DataType::Float32, static_shape(shape));
    g.add_output(out);
    let mut node = Node::new(NodeId(0), op, inputs, vec![out]);
    if op == "Gemm" {
        node.attributes.insert("transB".into(), Attribute::Int(1));
        node.attributes
            .insert("alpha".into(), Attribute::Float(0.5));
        node.attributes.insert("beta".into(), Attribute::Float(2.));
    }
    g.insert_node(node)
}

fn chain(g: &mut Graph, y: ValueId) -> ValueId {
    let index = g.outputs().len();
    append(g, y, "Softmax");
    let probabilities = g.remove_output(index);
    append(g, probabilities, "CumSum");
    g.remove_output(index)
}

#[test]
fn terminal_math_checks_all_ports_and_preserves_unlowered_regions() -> anyhow::Result<()> {
    let mut base = Graph::new();
    base.set_opset_import("", 29);
    base.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
    let [x, alpha, gain, y] =
        std::array::from_fn(|_| base.create_value(DataType::Float32, static_shape([1, 2, 3, 5])));
    for v in [x, alpha, gain] {
        base.add_input(v);
    }
    base.insert_node(
        snake::Snake {
            x,
            alpha,
            gain,
            output: y,
        }
        .into_node(),
    );
    let snake = base.node(base.value(y).producer().unwrap());
    assert!(standalone_graph_op(&base, snake));
    assert!(has_gpu_compute(&base));
    let mut invalid = base.clone();
    // The encoder pins a local revision. Clear it to test imported revisions.
    invalid.node_mut(snake.id()).set_version(None);
    invalid.set_opset_import(crate::drift::DRIFT_DOMAIN, 2);
    assert!(!standalone_graph_op(&invalid, invalid.node(snake.id())));
    assert!(!has_gpu_compute(&invalid));
    for &op in OPS {
        let mut g = base.clone();
        let id = append(&mut g, y, op);
        check_dense_ports(&mut g, id);
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g))?;
        let restored = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        assert!(plan::lowered(&restored, true)?.is_some(), "{op}");
        let mut n = g.node(id).clone();
        if matches!(op, "MatMul" | "Gemm") {
            let bank = n.inputs()[1].unwrap();
            for (ty, shape) in [
                (DataType::Float16, g.value(bank).shape().to_vec()),
                (DataType::Float32, static_shape([3, 3])),
            ] {
                let rhs = g.create_value(ty, shape);
                g.add_input(rhs);
                let mut bad = n.clone();
                bad.set_input(1, Some(rhs));
                assert!(plan::replay_standard(&g, &bad).is_none(), "{op}");
            }
            if op == "Gemm" {
                let mut projection = n.clone();
                projection.set_inputs(n.inputs()[..2].to_vec());
                projection.attributes.retain(|k, _| k == "transB");
                assert!(plan::replay_standard(&g, &projection).is_none());
                let bias = g.create_value(DataType::Float32, static_shape([3]));
                g.add_input(bias);
                let mut bad = n.clone();
                bad.set_input(2, Some(bias));
                assert!(plan::replay_standard(&g, &bad).is_none());
            } else {
                let mut computed = g.clone();
                let source = computed.create_value(DataType::Float32, static_shape([2, 5]));
                computed.add_input(source);
                let rhs = computed.create_value(DataType::Float32, static_shape([5, 2]));
                computed.insert_node(Node::new(
                    NodeId(0),
                    "Transpose",
                    vec![Some(source)],
                    vec![rhs],
                ));
                computed.replace_input(id, 1, Some(rhs));
                assert!(plan::lowered(&computed, true)?.is_none());
            }
        }
        let mut invalid = n.clone();
        invalid.attributes.insert("axis".into(), Attribute::Int(4));
        assert!(plan::replay_standard(&g, &invalid).is_none(), "{op}");
        let wrong = g.create_value(DataType::Float32, static_shape([31]));
        g.add_output(wrong);
        let mut bad = n.clone();
        bad.set_output(0, Some(wrong));
        assert!(plan::replay_standard(&g, &bad).is_none(), "{op}");
        if op.starts_with("Reduce") || op.starts_with("Cum") {
            let mut dynamic = n.clone();
            let axes = n.inputs()[1].unwrap();
            let value = g.create_value(DataType::Int64, g.value(axes).shape().to_vec());
            g.add_input(value);
            dynamic.set_input(1, Some(value));
            assert!(plan::replay_standard(&g, &dynamic).is_none(), "{op}");
        }
        if op == "LayerNormalization" {
            n.set_input(2, None);
            assert!(plan::replay_standard(&g, &n).is_some());
        }
        n.set_input(0, None);
        assert!(plan::replay_standard(&g, &n).is_none(), "{op}");
    }
    let mut branched = base.clone();
    let prefix = chain(&mut branched, y);
    for &op in OPS {
        append(&mut branched, prefix, op);
    }
    let encoded = nxrt_loader::encode_model(&nxrt_loader::Model::new(&branched))?;
    drop(branched);
    let mut loaded = nxrt_loader::load_model_ir_bytes(&encoded, &Default::default())?;
    assert!(plan::lowered(&loaded, true)?.is_some());
    let scan = loaded
        .nodes()
        .values()
        .find(|n| {
            n.op_type == "CumSum" && n.output_values().any(|v| !loaded.consumers(v).is_empty())
        })
        .unwrap();
    let shared = scan.outputs()[0].unwrap();
    loaded.add_output(shared);
    assert!(plan::lowered(&loaded, true)?.is_some());
    let id = loaded
        .nodes()
        .values()
        .find(|n| n.op_type == "LayerNormalization")
        .unwrap()
        .id();
    loaded.replace_input(id, 1, Some(shared));
    assert!(plan::lowered(&loaded, true)?.is_none());

    let sq = base.create_value(DataType::Float32, static_shape([1, 2, 3, 5]));
    base.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(y), Some(y)],
        vec![sq],
    ));
    append(&mut base, sq, "ReduceSum");
    assert!(plan::lowered(&base, true)?.is_none());
    Ok(())
}

#[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
#[test]
#[ignore = "requires Metal"]
fn metal_reloaded_snake_with_terminal_math() -> anyhow::Result<()> {
    for chained in [false, true] {
        run_terminal_math(chained)?;
    }
    Ok(())
}

#[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
fn run_terminal_math(chained: bool) -> anyhow::Result<()> {
    use crate::drift::tests::decoder_block::{host_run, snake_graph};
    let mut g = snake_graph(1);
    let y = g.remove_output(0);
    let y = if chained { chain(&mut g, y) } else { y };
    for &op in OPS {
        append(&mut g, y, op);
    }
    let x: Vec<f32> = (1..=30).map(|i| (i % 7 + 1) as f32 / 4.).collect();
    let input = x.clone();
    let mut x = x;
    if chained {
        for row in x.chunks_mut(5) {
            let z = row.iter().map(|v| v.exp()).sum::<f32>();
            let mut cumulative = 0.;
            for value in row {
                cumulative += value.exp() / z;
                *value = cumulative;
            }
        }
    }
    let reference = |op: &str| -> Vec<f32> {
        if op == "GlobalAveragePool" {
            return x.chunks(15).map(|r| r.iter().sum::<f32>() / 15.).collect();
        }
        let mut result = Vec::new();
        for row in x.chunks(5) {
            let sum = row.iter().sum::<f32>();
            let ss = row.iter().map(|a| a * a).sum::<f32>();
            let mean = sum / 5.;
            match op {
                "MatMul" | "Gemm" => {
                    let dot = row
                        .iter()
                        .enumerate()
                        .map(|(i, x)| i as f32 * x)
                        .sum::<f32>();
                    result.extend(if op == "MatMul" {
                        [dot, sum]
                    } else {
                        [dot * 0.5 + 0.5, sum * 0.5 - 1.]
                    });
                }
                "ReduceSum" => result.push(sum),
                "ReduceMean" => result.push(mean),
                "ReduceProd" => result.push(row.iter().product()),
                "ReduceMin" => result.push(row.iter().copied().reduce(f32::min).unwrap()),
                "ReduceMax" => result.push(row.iter().copied().reduce(f32::max).unwrap()),
                "ReduceSumSquare" => result.push(ss),
                "ReduceL2" => result.push(ss.sqrt()),
                "CumSum" | "CumProd" => {
                    for k in 1..=row.len() {
                        result.push(if op == "CumSum" {
                            row[..k].iter().sum()
                        } else {
                            row[..k].iter().product()
                        });
                    }
                }
                "Softmax" => {
                    let z = row.iter().map(|v| v.exp()).sum::<f32>();
                    result.extend(row.iter().map(|v| v.exp() / z));
                }
                "LayerNormalization" => {
                    let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 5.;
                    result.extend(
                        row.iter()
                            .map(|v| 1.5 * (v - mean) / (var + 1e-5).sqrt() + 0.25),
                    );
                }
                "RMSNormalization" => {
                    result.extend(row.iter().map(|v| 1.5 * v / (ss / 5. + 1e-5).sqrt()))
                }
                _ => unreachable!(),
            }
        }
        result
    };
    let expected: Vec<_> = OPS.iter().map(|op| reference(op)).collect();
    check_replay(g, crate::fusion::Rules::DriftSnake, "Snake", |exe| {
        let mut data = vec![input.clone(), vec![0.; 5], vec![1.; 5]];
        data.extend(expected.iter().map(|v| vec![f32::NAN; v.len()]));
        let outputs = (3..data.len()).collect::<Vec<_>>();
        host_run(exe, &mut data, &[0, 1, 2], &outputs)?;
        for ((op, values), actual) in OPS.iter().zip(&expected).zip(&data[3..]) {
            for (i, (&a, &b)) in actual.iter().zip(values).enumerate() {
                assert!(
                    (a - b).abs() < 2e-5 * (1. + b.abs()),
                    "{op}[{i}] got {a}, expected {b}"
                );
            }
        }
        Ok(())
    })?;
    Ok(())
}

#[test]
fn typed_terminal_ports_preserve_precision_and_axis_geometry() {
    for (op, ty) in [
        ("ReduceMin", DataType::Int64),
        ("ReduceMax", DataType::Int64),
        ("CumSum", DataType::Int64),
        ("LayerNormalization", DataType::Float16),
        ("LayerNormalization", DataType::BFloat16),
        ("RMSNormalization", DataType::Float16),
        ("RMSNormalization", DataType::BFloat16),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(ty, static_shape([2, 32]));
        g.add_input(x);
        let mut dims = vec![2, 32];
        let arg = if ty == DataType::Int64 {
            let axes = if op == "CumSum" {
                vec![]
            } else {
                dims[1] = 1;
                vec![1]
            };
            literal(&mut g, ty, axes, (-1i64).to_le_bytes().to_vec())
        } else {
            let scale = g.create_value(ty, static_shape([32]));
            g.add_input(scale);
            scale
        };
        let y = g.create_value(ty, static_shape(dims.iter().copied()));
        g.add_output(y);
        let mut n = Node::new(NodeId(0), op, vec![Some(x), Some(arg)], vec![y]);
        let id = g.insert_node(n.clone());
        check_dense_ports(&mut g, id);
        let wrong = g.create_value(DataType::Float32, static_shape(dims));
        g.add_output(wrong);
        n.set_output(0, Some(wrong));
        assert!(plan::replay_standard(&g, &n).is_none(), "{op}");
    }
}
