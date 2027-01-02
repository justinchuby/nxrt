//! Round trip the actual winning schedule, not a hand-written private node.
use super::*;
use crate::drift::tests::decoder_block::{host_run, snake_graph};
use nxrt_ir::{TensorData, static_shape};
use nxrt_optimizer::ablation::{Ablation, Fusion};
fn check_provider(
    g: &Graph,
    rule: Fusion,
    name: &str,
    disabled: impl Fn(&[&str]),
) -> anyhow::Result<()> {
    let path =
        std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).expect("Metal library"));

    for (policy, enabled) in [
        (Ablation::default(), true),
        (Ablation::default().without_exact([rule.clone()]), false),
    ] {
        let policy = policy.observed();
        // SAFETY: the same operator-supplied Metal library as check_replay.
        let provider =
            unsafe { crate::open_provider_with_ablation(&path, "metal", policy.clone())? };
        let mut candidate = g.clone();
        for pass in provider.custom_passes() {
            pass.run(&mut candidate, &PassContext::new())?;
        }
        candidate.validate().unwrap();
        let counts = policy.snapshot().remove(&rule).unwrap_or_default();
        assert_eq!(
            (counts.changed, counts.skipped),
            (usize::from(enabled), usize::from(!enabled))
        );
        let ops: Vec<_> = candidate
            .nodes()
            .values()
            .filter(|n| {
                !plan::constant_parameter(&candidate, n)
                    || n.outputs().iter().flatten().any(|&id| {
                        !candidate.consumers(id).is_empty() || selection::observable(&candidate, id)
                    })
            })
            .map(|n| n.op_type.as_str())
            .collect();
        if enabled {
            assert_eq!(ops, [name]);
        } else {
            disabled(&ops);
        }
    }
    Ok(())
}

pub(in crate::drift) fn check_replay(
    source: Graph,
    rule: Fusion,
    name: &str,
    execute: impl Fn(&Executable) -> anyhow::Result<()>,
) -> anyhow::Result<Graph> {
    check_replay_with_aliases(source, rule, name, &[], execute)
}

pub(super) fn check_replay_with_aliases(
    source: Graph,
    rule: Fusion,
    name: &str,
    aliases: &[bool],
    execute: impl Fn(&Executable) -> anyhow::Result<()>,
) -> anyhow::Result<Graph> {
    use crate::fusion::Rules;
    match name {
        "SplitGLU" | "ProjectedGLU" => {
            check_provider(&source, Rules::DriftSplitGluFusion, name, |ops| {
                assert!(!ops.contains(&name))
            })?
        }
        "RotaryLayout" | "RotaryRmsPair" => {
            check_provider(&source, Rules::DriftRotaryFusion, name, |ops| {
                assert!(!ops.contains(&name))
            })?
        }
        "RoundedProjection" => {
            check_provider(&source, Rules::DriftRoundedProjectionFusion, name, |ops| {
                assert!(!ops.contains(&name))
            })?
        }
        "ScatterElementsPair" if aliases.is_empty() => {
            check_provider(&source, Rules::DriftScatterElementsFusion, name, |ops| {
                assert!(!ops.contains(&name))
            })?
        }
        "TensorScatterPair" => {
            check_provider(&source, Rules::DriftTensorScatterFusion, name, |ops| {
                assert!(!ops.contains(&name))
            })?
        }
        "DenseSwiGLU" => check_provider(&source, Rules::DriftDenseSwiGluFusion, name, |ops| {
            assert!(!ops.contains(&name))
        })?,
        "NgramIndex" => check_provider(&source, Rules::DriftNgramIndexFusion, name, |ops| {
            assert!(!ops.contains(&name))
        })?,
        "ConditionedNgramGate" => {
            check_provider(&source, Rules::DriftNgramGateFusion, name, |ops| {
                assert!(!ops.contains(&name))
            })?
        }
        "FlatStreamRMS" | "ResidualAddRMS" => {
            check_provider(&source, Rules::DriftStreamRmsFusion, name, |ops| {
                assert!(!ops.contains(&name))
            })?
        }
        "Q8HalfPair" => check_provider(&source, Rules::DriftQ8HalfFusion, name, |ops| {
            assert!(!ops.contains(&name))
        })?,
        "Q8SplitGate" => check_provider(&source, Rules::DriftQ8SplitFusion, name, |ops| {
            assert!(!ops.contains(&name))
        })?,
        "Q8QKVGatedProjection" => check_provider(&source, Rules::DriftQ8QkvFusion, name, |ops| {
            assert!(
                ops.contains(&"Q8SplitGate") && ops.contains(&"Q8ProjectionPair"),
                "{ops:?}"
            )
        })?,
        "Q8GatedProjection" => check_provider(&source, Rules::DriftQ8GateFusion, name, |ops| {
            assert!(!ops.contains(&name))
        })?,
        "PackedSwiGLU" => check_provider(&source, Rules::DriftPackedSwiGluFusion, name, |ops| {
            assert!(!ops.contains(&name))
        })?,
        "Q8SwiGLURouter" => check_provider(&source, Rules::DriftSwiGluRouterFusion, name, |ops| {
            assert!(
                ops.contains(&"PackedSwiGLU") && ops.contains(&"ProjectionPair"),
                "{ops:?}"
            );
        })?,
        _ => {}
    }
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the built Metal backend"))?;
    // SAFETY: the backend is supplied by the operator for this hardware test.
    let base = unsafe { Device::open(std::path::Path::new(&path), 0)? };

    let bytes = {
        let prepared = prepare::prepare(base.api(), &base.info()?, true, &source)?;
        let selected = plan::discover(prepared.as_ref(), &base.info()?, true, aliases, base.api())?;
        let lowered = selected.program.graph();
        let mut calls = lowered
            .nodes()
            .values()
            .filter(|n| n.domain() == crate::drift::DRIFT_DOMAIN);
        let op = calls.next().expect("missing private winner");
        assert_eq!(op.op_type, name);
        assert!(op.attr("body").is_none() && lowered.subgraphs().is_empty());
        assert!(calls.next().is_none());
        nxrt_loader::encode_model(&nxrt_loader::Model::new(lowered))?
    };
    drop(source);
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    assert!(admits_source(&graph));
    if matches!(name, "SumSquares" | "PermutedGate") {
        check_parameter_call(base.api().clone(), &graph, name)?;
    }
    let run = |policy: Ablation, enabled: bool| -> anyhow::Result<_> {
        let mut api = base.api().clone();
        api.ablation = policy.observed();
        let device = Device::open_device(api, 0)?;
        let before = plan::DISCOVERIES.with(|v| v.get());
        let exe = if matches!(
            name,
            "TensorScatterPair" | "ScatterElementsPair" | "SelectedRowDot"
        ) {
            let (exe, status, _, _) = compile_graph(
                &|_| false,
                &device,
                &graph,
                crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
                &[],
                None,
            )?;
            assert_eq!(
                status.checked,
                graph.inputs().len() == 5 || name == "SelectedRowDot"
            );
            exe
        } else {
            compile(&device, &graph)?
        };
        assert_eq!(plan::DISCOVERIES.with(|v| v.get()), before);
        execute(&exe)?;
        let report = &device.api().ablation;
        if name == "ConditionedNgramGate" {
            let child = report
                .snapshot()
                .remove(&Rules::DriftFlatStreamRms)
                .unwrap_or_default();
            let local = graph.inputs().len() == 6;
            assert_eq!(
                child.changed,
                if enabled {
                    0
                } else if local {
                    3
                } else {
                    2
                }
            );
        }
        let counts = report.snapshot().remove(&rule).unwrap_or_default();
        assert_eq!(
            (counts.changed, counts.skipped),
            (usize::from(enabled), usize::from(!enabled))
        );
        Ok(report.partitions())
    };
    let on = run(Ablation::default(), true)?;
    let off = run(Ablation::default().without_exact([rule.clone()]), false)?;
    assert_eq!((on.len(), off.len()), (1, 1));
    assert_ne!(on, off);

    let scratch = match name {
        "FlatStreamRMS" | "ResidualAddRMS" => 16,
        "ConditionedNgramGate" if graph.inputs().len() == 6 => 64,
        "ConditionedNgramGate" => 48,
        _ => return Ok(graph),
    };
    for bytes in [scratch - 1, scratch] {
        let mut api = base.api().clone();
        api.test_workgroup_limit = bytes;
        api.ablation = Ablation::default().observed();
        let limited = Device::open_device(api, 0)?;
        execute(&compile(&limited, &graph)?)?;
        let counts = limited
            .api()
            .ablation
            .snapshot()
            .remove(&rule)
            .unwrap_or_default();
        assert_eq!(
            counts.changed,
            usize::from(bytes == scratch),
            "{name} at {bytes} bytes"
        );
    }

    Ok(graph)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn metal_reloaded_snake_runs_both_kernels_without_discovery() -> anyhow::Result<()> {
    let mut graph = check_replay(
        snake_graph(2),
        crate::fusion::Rules::DriftSnake,
        "Snake",
        |exe| {
            let mut values = vec![
                (0..60).map(|i| (i as f32 - 15.) * 0.25).collect(),
                vec![1., 2., 3., 4., 5.],
                vec![0.1, 0.2, 0.3, 0.4, 0.5],
                vec![f32::NAN; 60],
            ];
            host_run(exe, &mut values, &[0, 1, 2], &[3])?;
            for i in 0..60 {
                let x = values[0][i];
                let sine = (x * values[1][i % 5]).sin();
                let want = x + sine * sine * values[2][i % 5];
                assert!((values[3][i] - want).abs() < 2e-6);
            }

            Ok(())
        },
    )?;
    let id = graph.nodes().keys().next().unwrap();
    graph
        .node_mut(id)
        .attributes_mut()
        .insert("gain".into(), nxrt_ir::Attribute::Int(1));
    assert!(!admits_source(&graph));
    assert!(plan::lowered(&graph, true)?.is_none());
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn metal_reloaded_sum_squares_preserves_normalization() -> anyhow::Result<()> {
    for rows in [1, 3] {
        check_sum_squares(rows)?;
    }
    Ok(())
}

fn check_sum_squares(rows: usize) -> anyhow::Result<()> {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let mut value = |width| g.create_value(DataType::Float32, static_shape([1, rows, 3, width]));
    let [x, square, sum, shifted, norm, y] = [128, 128, 1, 1, 1, 128].map(&mut value);
    let axes = g.create_value(DataType::Int64, static_shape([1]));
    let epsilon = g.create_value(DataType::Float32, static_shape([]));
    g.set_initializer(
        axes,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], (-1i64).to_le_bytes().to_vec()).into(),
        ),
    );
    g.set_initializer(
        epsilon,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![], 0.25f32.to_le_bytes().to_vec()).into(),
        ),
    );
    g.add_input(x);
    g.add_output(y);
    for (op, inputs, out) in [
        ("Mul", vec![x, x], square),
        ("ReduceSum", vec![square, axes], sum),
        ("Add", vec![sum, epsilon], shifted),
        ("Sqrt", vec![shifted], norm),
        ("Div", vec![x, norm], y),
    ] {
        g.insert_node(Node::new(
            NodeId(0),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![out],
        ));
    }
    let mut g = check_replay(
        g,
        crate::fusion::Rules::DriftL2Square,
        "SumSquares",
        |exe| {
            let mut v = vec![
                (0..384 * rows)
                    .map(|i| if i < 128 { 0. } else { (i % 17) as f32 - 6. })
                    .collect(),
                vec![f32::NAN; 384 * rows],
            ];
            host_run(exe, &mut v, &[0], &[1])?;
            for (x, y) in v[0].chunks_exact(128).zip(v[1].chunks_exact(128)) {
                let norm = (x.iter().map(|v| v * v).sum::<f32>() + 0.25).sqrt();
                assert!(x.iter().zip(y).all(|(&x, &y)| (x / norm - y).abs() < 1e-6));
            }
            Ok(())
        },
    )?;
    let axes = g
        .nodes()
        .values()
        .find(|n| n.op_type == "SumSquares")
        .unwrap()
        .inputs()[1]
        .unwrap();
    g.set_initializer(
        axes,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 2i64.to_le_bytes().to_vec()).into(),
        ),
    );
    assert!(plan::lowered(&g, true)?.is_none());
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn metal_reloaded_projection_pair_keeps_both_outputs() -> anyhow::Result<()> {
    for (rows, k, n, column) in [(1, 32, 4, true), (3, 8, 5, false), (2, 8, 4, false)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let mut v = |shape| g.create_value(DataType::Float32, static_shape(shape));
        let x = v([rows, k]);
        let w = v([n, k]);
        let gate = v(if column { [k, 1] } else { [1, k] });
        let raw = v([rows, 1]);
        let probability = v([rows, 1]);
        let wt = v([k, n]);
        let scores = v([rows, n]);
        let bank = if rows == 2 {
            let flat = v([1, n * k]);
            let shape = g.create_value(DataType::Int64, static_shape([2]));
            g.set_initializer(
                shape,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Int64,
                        vec![2],
                        [n as i64, -1]
                            .into_iter()
                            .flat_map(i64::to_le_bytes)
                            .collect(),
                    )
                    .into(),
                ),
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(flat), Some(shape)],
                vec![w],
            ));
            flat
        } else {
            w
        };
        for input in [x, bank, gate] {
            g.add_input(input);
        }
        // Publish the gate first, independently of private output order.
        g.add_output(probability);
        g.add_output(scores);
        let gate_rhs = if column {
            gate
        } else {
            let gt = g.create_value(DataType::Float32, static_shape([k, 1]));
            g.insert_node(Node::new(
                NodeId(0),
                "Transpose",
                vec![Some(gate)],
                vec![gt],
            ));
            gt
        };
        for (name, ins, out) in [
            ("MatMul", vec![x, gate_rhs], raw),
            ("Sigmoid", vec![raw], probability),
            ("Transpose", vec![w], wt),
            ("MatMul", vec![x, wt], scores),
        ] {
            g.insert_node(Node::new(
                NodeId(0),
                name,
                ins.into_iter().map(Some).collect(),
                vec![out],
            ));
        }
        // Exercise the provider pass order as well as compiler selection.
        // An earlier singleton pass used to consume both transposes here.
        if rows == 3 {
            check_provider(
                &g,
                crate::fusion::Rules::DriftProjectionPair,
                "ProjectionPair",
                |ops| {
                    assert_eq!(ops.iter().filter(|&&op| op == "FusedMatMul").count(), 2);
                },
            )?;
        }
        let graph = check_replay(
            g,
            crate::fusion::Rules::DriftOrderedMatMuls,
            "ProjectionPair",
            |exe| {
                let data = |len: usize, offset: usize| {
                    (0..len)
                        .map(|i| ((i + offset) % 13) as f32 / 8. - 0.75)
                        .collect()
                };
                let mut values = vec![
                    data(rows * k, 0),
                    data(n * k, 4),
                    data(k, 7),
                    vec![f32::NAN; rows],
                    vec![f32::NAN; rows * n],
                ];
                host_run(exe, &mut values, &[0, 1, 2], &[3, 4])?;
                for (r, row) in values[0].chunks_exact(k).enumerate() {
                    let dot = |w: &[f32]| row.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
                    let p = 1. / (1. + (-dot(&values[2])).exp());
                    assert!((p - values[3][r]).abs() < 2e-6);
                    for (c, weight) in values[1].chunks_exact(k).enumerate() {
                        assert!((dot(weight) - values[4][r * n + c]).abs() < 1e-6);
                    }
                }
                Ok(())
            },
        )?;
        let call = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "ProjectionPair")
            .unwrap();
        assert_eq!(
            call.outputs(),
            &[Some(graph.outputs()[1]), Some(graph.outputs()[0])]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn metal_reloaded_permuted_gate_checks_both_views() -> anyhow::Result<()> {
    for flat in [false, true] {
        let (mut g, _) = super::super::tests::grouped_gate_graph(flat);
        if flat {
            let id = g
                .nodes()
                .values()
                .find(|n| {
                    n.op_type == "Reshape" && g.value(n.outputs()[0].unwrap()).shape().len() == 3
                })
                .unwrap()
                .inputs()[1]
                .unwrap();
            g.remove_initializer(id);
            let mut c = Node::new(NodeId(0), "Constant", vec![], vec![id]);
            c.attributes.insert(
                "value_ints".into(),
                nxrt_ir::Attribute::Ints(vec![1, 1, -1]),
            );
            g.insert_node(c);
        }
        let graph = check_replay(
            g,
            crate::fusion::Rules::DriftPermutedGate,
            "PermutedGate",
            |exe| {
                let mut v = vec![
                    (0..48).map(|i| (i as f32 - 24.) / 7.).collect(),
                    (0..48).map(|i| ((i * 7 % 17) as f32 - 8.) / 3.).collect(),
                    vec![f32::NAN; 48],
                ];
                host_run(exe, &mut v, &[0, 1], &[2])?;
                for i in 0..48 {
                    let head = i / 8;
                    let src = ((head % 2) * 3 + head / 2) * 8 + i % 8;
                    let expected = v[1][i] / (1. + (-v[0][src]).exp());
                    assert!((v[2][i] - expected).abs() < 2e-6);
                }
                Ok(())
            },
        )?;
        assert_eq!(
            graph
                .nodes()
                .values()
                .find(|n| n.op_type == "PermutedGate")
                .unwrap()
                .input_values()
                .count(),
            3 + usize::from(flat)
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn metal_reloaded_gated_rms_preserves_head_order_and_range() -> anyhow::Result<()> {
    use crate::drift::tests::decoder_block::{permuted_rms_graph, plain_rms_gate_graph};
    for (plain, flat, sliced, rows) in [
        (true, false, false, 1),
        (false, false, false, 1),
        (false, true, true, 1),
        (false, false, true, 1),
        (false, false, false, 3),
    ] {
        let (heads, width, prefix, eps) = if plain {
            (2, 128, 0, 1e-5f32)
        } else {
            (6, 8, if sliced { 16 } else { 0 }, 0.03125)
        };
        let source = if plain {
            plain_rms_gate_graph().0
        } else {
            permuted_rms_graph(rows, flat, sliced, prefix, eps)
        };
        check_provider(
            &source,
            crate::fusion::Rules::DriftGatedRmsFusion,
            "GatedRMS",
            |ops| {
                assert!(!ops.contains(&"GatedRMS"));
                assert!(ops.contains(&"RMSNormalization"));
            },
        )?;
        let mut graph = check_replay(
            source,
            crate::fusion::Rules::DriftGatedRms,
            "GatedRMS",
            |exe| {
                let n = rows * heads * width;
                let mut v = vec![
                    (0..n).map(|i| ((i * 7 % 23) as f32 - 11.) * 0.12).collect(),
                    (0..width).map(|i| 0.25 + (i % 11) as f32 * 0.1).collect(),
                    (0..prefix + n)
                        .map(|i| {
                            if i < prefix {
                                99.
                            } else {
                                ((i * 5 % 29) as f32 - 14.) * 0.1
                            }
                        })
                        .collect(),
                    vec![f32::NAN; n],
                ];
                host_run(exe, &mut v, &[0, 1, 2], &[3])?;
                for (head, row) in v[0].chunks_exact(width).enumerate() {
                    let denom =
                        (row.iter().map(|x| x * x).sum::<f32>() / width as f32 + eps).sqrt();
                    let src = if plain {
                        head
                    } else {
                        let local = head % heads;
                        head - local + (local % 2) * 3 + local / 2
                    };
                    for (c, &x) in row.iter().enumerate() {
                        let gate = v[2][prefix + src * width + c];
                        let want = x / denom * v[1][c] / (1. + (-gate).exp());
                        assert!((v[3][head * width + c] - want).abs() < 1e-5);
                    }
                }
                Ok(())
            },
        )?;
        let id = graph.nodes().keys().next().unwrap();
        assert_eq!(graph.num_nodes(), 1);
        let n = graph.node(id);
        assert_eq!(n.inputs().len(), 3);
        assert_eq!(n.attr("offset").unwrap().as_int(), Some(prefix as i64));
        assert_eq!(n.attr("epsilon").unwrap().as_float(), Some(eps));
        graph
            .node_mut(id)
            .attributes_mut()
            .insert("offset".into(), nxrt_ir::Attribute::Int(prefix as i64 + 4));
        assert!(plan::lowered(&graph, true)?.is_none());
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn metal_reloaded_snake_with_standard_pointwise_consumers() -> anyhow::Result<()> {
    // Fan out a real private winner. Every consumer is observable, so an
    // omitted dispatch or a port-order change is visible after ONNX reload.
    let mut g = snake_graph(1);
    let x = g.inputs()[0];
    let y = g.remove_output(0);
    for &(name, binary) in POINTWISE {
        let args = if binary {
            vec![Some(y), Some(x)]
        } else {
            vec![Some(y)]
        };
        let z = g.create_value(DataType::Float32, static_shape([1, 2, 3, 5]));
        g.insert_node(Node::new(NodeId(0), name, args, vec![z]));
        g.add_output(z);
    }
    check_replay(g, crate::fusion::Rules::DriftSnake, "Snake", |exe| {
        // With alpha = pi/2 and unit gain, Snake maps 0.5 to 1 and
        // 1 to 2. These exact targets also give independent GELU references.
        let mut data = vec![
            (0..30).map(|i| if i % 2 == 0 { 0.5 } else { 1. }).collect(),
            vec![std::f32::consts::FRAC_PI_2; 5],
            vec![1.; 5],
        ];
        data.extend(POINTWISE.iter().map(|_| vec![f32::NAN; 30]));
        host_run(
            exe,
            &mut data,
            &[0, 1, 2],
            &(3..3 + POINTWISE.len()).collect::<Vec<_>>(),
        )?;
        for ((name, _), values) in POINTWISE.iter().zip(&data[3..]) {
            for (index, &actual) in values.iter().enumerate() {
                let x = data[0][index];
                let y = 2. * x;
                let sigmoid = 1. / (1. + (-y).exp());
                let gelu = if index % 2 == 0 {
                    0.841_344_8
                } else {
                    1.954_499_7
                };
                let want = match *name {
                    "Tanh" => y.tanh(),
                    "Log" => y.ln(),
                    "Sub" => y - x,
                    "Exp" => y.exp(),
                    "Abs" | "Relu" | "Max" | "LogCumSumExp" => y,
                    "Min" => x,
                    "Sign" => 1.,
                    "Sqrt" => y.sqrt(),
                    "Reciprocal" => y.recip(),
                    "Pow" => y.powf(x),
                    "Mul" => y * x,
                    "Div" => y / x,
                    "Neg" => -y,
                    "Sigmoid" => sigmoid,
                    "Swish" => y * sigmoid,
                    "SwiGLU" => y * sigmoid * x,
                    "Softplus" => y.exp().ln_1p(),
                    "Cos" => y.cos(),
                    "Sin" => y.sin(),
                    "Add" => y + x,
                    "Gelu" => gelu,
                    "GeGLU" => gelu * x,
                    "Expm1" => y.exp_m1(),
                    "Log1p" => y.ln_1p(),
                    _ => unreachable!(),
                };
                assert!(
                    (actual - want).abs() < 2e-5,
                    "{name}[{index}] got {actual}, expected {want}"
                );
            }
        }
        Ok(())
    })?;
    Ok(())
}

// Run the single-node ABI in addition to the partition replay above. Changing
// either recipe must fail before publication, then the same kernel can retry.
fn check_parameter_call(api: Api, graph: &Graph, name: &str) -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    let n = graph.nodes().values().find(|n| n.op_type == name).unwrap();
    assert!(standalone_graph_op(graph, n));
    let live = if name == "SumSquares" { 1 } else { 2 };
    let mut params = (live..n.input_values().count())
        .map(|slot| constant_i64(graph, n, slot))
        .collect::<Result<Vec<_>>>()?;
    let layouts = n
        .input_values()
        .chain(n.output_values())
        .map(|id| {
            let shape = logical_shape(graph, id)?;
            let strides = compute_contiguous_strides(&shape)?;
            Ok((shape, strides))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let kernel = prepare_graph_op(api, graph, n)?;
    let (out, inputs) = layouts.split_last().unwrap();
    let mut meta: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, (shape, _))| {
            TensorMetadata::new(
                if i < live {
                    DataType::Float32
                } else {
                    DataType::Int64
                },
                shape,
                true,
            )
        })
        .collect();
    let omitted = n.inputs().last() == Some(&None);
    if omitted {
        meta.push(TensorMetadata::new(DataType::Int64, &[], false));
    }
    assert_eq!(
        kernel.resolve_output_shapes(&meta)?,
        Some(vec![out.0.clone()])
    );
    assert!(kernel.resolve_output_shapes(&meta[..live]).is_err());
    let x = vec![if live == 1 { 0.5f32 } else { 0. }; inputs[0].0.iter().product()];
    let data = vec![2f32; x.len()];
    let mut result = vec![f32::NAN; out.0.iter().product()];
    let run = |params: &[Vec<i64>], result: &mut [f32]| {
        let mut views = inputs
            .iter()
            .enumerate()
            .map(|(i, (shape, strides))| {
                let ptr = if i >= live {
                    params[i - live].as_ptr().cast()
                } else if i == 0 {
                    x.as_ptr().cast()
                } else {
                    data.as_ptr().cast()
                };
                TensorView::new(
                    DevicePtr(ptr),
                    meta[i].dtype,
                    shape,
                    strides,
                    DeviceId::cpu(),
                )
            })
            .collect::<Vec<_>>();
        if omitted {
            views.push(TensorView::absent(DataType::Int64));
        }
        kernel.execute(
            &views,
            &mut [TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &out.0,
                &out.1,
                DeviceId::cpu(),
            )],
        )
    };
    for i in 0..params.len() {
        params[i][0] ^= 1;
        assert!(run(&params, &mut result).is_err());
        assert!(result.iter().all(|v| v.is_nan()));
        params[i][0] ^= 1;
    }
    run(&params, &mut result)?;
    assert!(
        result
            .iter()
            .all(|&v| v == if live == 1 { 32. } else { 1. })
    );
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn metal_shared_projection_ports_rebind_by_slot() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, RUNTIME_DOMAIN, packed_matmul};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let x = g.create_value(DataType::Float32, static_shape([1, 512]));
    const BYTES: usize = 4 * 16 * 34;
    let w = g.create_value(DataType::Uint8, static_shape([BYTES]));
    let c = g.create_value(DataType::Float32, static_shape([4]));
    let [k, v, a, b] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 4])));
    g.set_inputs(vec![x, w, c]);
    g.set_outputs(vec![b, a]);
    let mut pair = Node::new(
        NodeId(0),
        packed_matmul::PARALLEL_OP,
        vec![Some(x), Some(w), Some(w)],
        vec![k, v],
    )
    .with_domain(RUNTIME_DOMAIN);
    pair.attributes.insert("depth".into(), Attribute::Int(512));
    pair.attributes
        .insert("widths".into(), Attribute::Ints(vec![4, 4]));
    pair.attributes.insert(
        "weight_dtypes".into(),
        Attribute::Ints(vec![DataType::Uint8 as i64; 2]),
    );
    g.insert_node(pair);
    for (input, out) in [(k, a), (v, b)] {
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(input), Some(c)],
            vec![out],
        ));
    }
    FuseQ8Pair.run(&mut g, &PassContext::new())?;
    assert_eq!(g.num_nodes(), 1);
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g))?;
    drop(g);
    let g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    let n = g.nodes().values().next().unwrap();
    assert!(standalone_graph_op(&g, n));
    assert_eq!(n.inputs().len(), 5);
    assert_eq!(n.inputs()[1], n.inputs()[2]);
    assert_eq!(n.inputs()[3], n.inputs()[4]);
    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    // SAFETY: the operator supplies the trusted Metal test backend.
    let device = unsafe { Device::open(std::path::Path::new(&path), 0)? };
    let kernel = prepare_graph_op(device.api().clone(), &g, n)?;
    let bank = |q| {
        let mut data = [q; BYTES];
        for block in data.chunks_exact_mut(34) {
            block[..2].copy_from_slice(&half::f16::from_f32(1. / 512.).to_bits().to_le_bytes());
        }
        data
    };
    let (left, right) = (bank(2), bank(5));
    let x = [1f32; 512];
    let bias = [1f32; 4];
    let other = [-2f32; 4];
    for (w2, c2, expected) in [
        (&left, &bias, 3.),
        (&right, &bias, 6.),
        (&left, &other, 0.),
        (&right, &other, 3.),
    ] {
        let view = |ptr, dtype, shape, strides| {
            TensorView::new(DevicePtr(ptr), dtype, shape, strides, DeviceId::cpu())
        };
        let inputs = [
            view(x.as_ptr().cast(), DataType::Float32, &[1, 512], &[512, 1]),
            view(left.as_ptr().cast(), DataType::Uint8, &[BYTES], &[1]),
            view(w2.as_ptr().cast(), DataType::Uint8, &[BYTES], &[1]),
            view(bias.as_ptr().cast(), DataType::Float32, &[4], &[1]),
            view(c2.as_ptr().cast(), DataType::Float32, &[4], &[1]),
        ];
        let mut results = [[f32::NAN; 4]; 2];
        let mut outs = results.each_mut().map(|row| {
            TensorMut::new(
                DevicePtrMut(row.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 4],
                &[4, 1],
                DeviceId::cpu(),
            )
        });
        kernel.execute(&inputs, &mut outs)?;
        assert_eq!(results, [[3.; 4], [expected; 4]]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn metal_private_activation_with_packed_head() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, RUNTIME_DOMAIN, packed_matmul, sample_logits};
    let mut g = snake_graph(1);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    for mut v in g.values_mut() {
        v.set_shape(static_shape([1, 32]));
    }
    let activation = g.outputs()[0];
    let w = g.create_value(DataType::Uint8, static_shape([4 * 34]));
    let b = g.create_value(DataType::Float32, static_shape([4]));
    let params = g.create_value(DataType::Float32, static_shape([sample_logits::PARAMS_LEN]));
    for id in [w, b, params] {
        g.add_input(id);
    }
    let [raw, scores] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 4])));
    let token = g.create_value(DataType::Int32, static_shape([sample_logits::RESULT_LEN]));
    let mut projection = Node::new(
        NodeId(0),
        packed_matmul::OP,
        vec![Some(activation), Some(w)],
        vec![raw],
    )
    .with_domain(RUNTIME_DOMAIN);
    projection
        .attributes
        .insert("format".into(), Attribute::String("gguf:q8_0".into()));
    projection
        .attributes
        .insert("shape".into(), Attribute::Ints(vec![4, 32]));
    g.insert_node(projection);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(b), Some(raw)],
        vec![scores],
    ));
    g.insert_node(
        Node::new(
            NodeId(0),
            sample_logits::OP,
            vec![Some(scores), Some(params)],
            vec![token],
        )
        .with_domain(RUNTIME_DOMAIN),
    );
    g.set_outputs(vec![token, scores, raw, activation]);
    let mut bytes = Vec::new();
    for q in 1u8..=4 {
        bytes.extend(half::f16::from_f32(1. / 32.).to_le_bytes());
        bytes.extend([q; 32]);
    }
    let weights: Vec<_> = bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let restored = check_replay(g, crate::fusion::Rules::DriftSnake, "Snake", |exe| {
        let mut values = vec![
            vec![1.; 32],
            vec![std::f32::consts::FRAC_PI_2; 32],
            vec![1.; 32],
            weights.clone(),
            vec![0., 8., 0., 0.],
            sample_logits::encode_params(0., 0, 1., 0., true, 0.5, false).to_vec(),
            vec![f32::NAN; sample_logits::RESULT_LEN],
            vec![f32::NAN; 4],
            vec![f32::NAN; 4],
            vec![f32::NAN; 32],
        ];
        host_run(exe, &mut values, &[0, 1, 2, 3, 4, 5], &[6, 7, 8, 9])?;
        assert_eq!(
            values[6].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [1, 0]
        );
        assert_eq!(values[7], [2., 12., 6., 8.]);
        assert_eq!(values[8], [2., 4., 6., 8.]);
        assert_eq!(values[9], [2.; 32]);
        Ok(())
    })?;
    assert!(plan::lowered(&restored, false)?.is_none());
    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    // SAFETY: reuse the same trusted Metal backend as check_replay.
    let provider =
        unsafe { crate::open_provider_with_ablation(&path, "metal", Ablation::default())? };
    let banks = Default::default();
    assert!(provider.admits_whole_partition(&restored, &banks));
    let before = plan::DISCOVERIES.with(|v| v.get());
    let kernel = provider
        .compile_claimed_partition(&restored, &banks)?
        .expect("claimed terminal head");
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    let x = [1f32; 32];
    let alpha = [std::f32::consts::FRAC_PI_2; 32];
    let params = sample_logits::DeviceSampleParams::greedy().encode();
    let view = |ptr, dtype, shape, strides| {
        TensorView::new(DevicePtr(ptr), dtype, shape, strides, DeviceId::cpu())
    };
    for (bias, winner) in [([0f32, 8., 0., 0.], 1), ([0.; 4], 3)] {
        let inputs = [
            view(x.as_ptr().cast(), DataType::Float32, &[1, 32], &[32, 1]),
            view(alpha.as_ptr().cast(), DataType::Float32, &[1, 32], &[32, 1]),
            view(x.as_ptr().cast(), DataType::Float32, &[1, 32], &[32, 1]),
            view(bytes.as_ptr().cast(), DataType::Uint8, &[136], &[1]),
            view(bias.as_ptr().cast(), DataType::Float32, &[4], &[1]),
            view(
                params.as_ptr().cast(),
                DataType::Float32,
                &[sample_logits::PARAMS_LEN],
                &[1],
            ),
        ];
        let mut token = [-1i32; 2];
        let mut scores = [f32::NAN; 4];
        let mut raw = [f32::NAN; 4];
        let mut activated = [f32::NAN; 32];
        let out = |ptr, dtype, shape, strides| {
            TensorMut::new(DevicePtrMut(ptr), dtype, shape, strides, DeviceId::cpu())
        };
        kernel.execute(
            &inputs,
            &mut [
                out(token.as_mut_ptr().cast(), DataType::Int32, &[2], &[1]),
                out(
                    scores.as_mut_ptr().cast(),
                    DataType::Float32,
                    &[1, 4],
                    &[4, 1],
                ),
                out(raw.as_mut_ptr().cast(), DataType::Float32, &[1, 4], &[4, 1]),
                out(
                    activated.as_mut_ptr().cast(),
                    DataType::Float32,
                    &[1, 32],
                    &[32, 1],
                ),
            ],
        )?;
        assert_eq!(token, [winner, 0]);
        assert_eq!(activated, [2.; 32]);
        assert_eq!(raw, [2., 4., 6., 8.]);
        assert_eq!(scores, std::array::from_fn(|i| raw[i] + bias[i]));
    }
    assert_eq!(plan::DISCOVERIES.with(|v| v.get()), before);
    Ok(())
}

#[test]
#[ignore = "requires the Metal backend"]
fn metal_reloaded_selected_row_dot_checks_signed_indices() -> anyhow::Result<()> {
    let g = selected_dot::fixture(-1, false);
    check_replay(
        g,
        crate::fusion::Rules::DriftSelectedRowDot,
        "SelectedRowDot",
        |exe| {
            let weight = |r: usize, k: usize| ((r + 1) as f32) * ((k % 9) as f32 - 4.);
            let table = (0..7 * 132)
                .map(|i| {
                    let bits = |k| weight(i / 132, k).to_bits() >> 16;
                    f32::from_bits(bits(i % 132 * 2) | (bits(i % 132 * 2 + 1) << 16))
                })
                .collect();
            let x: Vec<_> = (0..264).map(|i| ((i % 13) as f32 - 6.) / 8.).collect();
            let ids = [-7i64, 0, 6, -1, 3, 3, 1, -3];
            let mut v = vec![table, vec![], x, vec![0.; 8], vec![0.]];
            for bad in [
                None,
                Some(7),
                Some(-8),
                Some(1i64 << 32),
                Some(-(1i64 << 32)),
                None,
            ] {
                let mut input = ids;
                if let Some(b) = bad {
                    input[6] = b;
                }
                v[1] = input
                    .into_iter()
                    .flat_map(|id| [f32::from_bits(id as u32), f32::from_bits((id >> 32) as u32)])
                    .collect();
                host_run(exe, &mut v, &[0, 1, 2], &[3, 4])?;
                assert_eq!(v[4][0] != 0., bad.is_some());
                if bad.is_none() {
                    for (i, id) in ids.into_iter().enumerate() {
                        let expected: f32 = (0..264)
                            .map(|k| weight(id.rem_euclid(7) as usize, k) * v[2][k])
                            .sum();
                        assert_eq!(v[3][i], expected);
                    }
                }
            }
            Ok(())
        },
    )?;
    Ok(())
}
