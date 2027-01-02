use super::*;

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_stream_tail_preserves_shared_projection() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut limited = device.api().clone();
    limited.test_workgroup_limit = 0;
    let constrained = Device::open_device(limited, 0)?;
    for streams in [2, 4] {
        check_stream_projection(&constrained, 1, streams)?;
    }
    for (rows, count) in [(1, 2), (1, 4), (2, 4), (3, 4), (4, 4), (5, 4)] {
        check_stream_projection(&device, rows, count)?;
    }
    Ok(())
}

fn stream_projection_graph(
    rows: usize,
    count: usize,
    dtype: nxrt_ir::DataType,
) -> (nxrt_ir::Graph, nxrt_ir::ValueId) {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, TensorData, WeightRef,
        dequantize_packed::Format,
        packed_matmul::{HALF_OP, OP},
        static_shape,
    };

    let columns = count * 4;
    let mut graph = ir();
    graph.set_opset_import(RUNTIME_DOMAIN, 1);
    let activation = graph.create_value(DataType::Float32, static_shape([rows, 256]));
    let q8 = dtype == DataType::Uint8;
    let weight_dims = if q8 {
        vec![columns * 8 * 34]
    } else {
        vec![columns, 256]
    };
    let weights = graph.create_value(dtype, static_shape(weight_dims));
    let streams = graph.create_value(DataType::Float32, static_shape([rows, columns]));
    for input in [activation, weights, streams] {
        graph.add_input(input);
    }
    let projected = graph.create_value(DataType::Float32, static_shape([rows, columns]));
    let gate = graph.create_value(DataType::Float32, static_shape([rows, columns]));
    let product = graph.create_value(DataType::Float32, static_shape([rows, columns]));
    let grouped = graph.create_value(DataType::Float32, static_shape([rows, count, 4]));
    let output = graph.create_value(DataType::Float32, static_shape([rows, 4]));
    let mut constant = |data: &[i64]| {
        let shape = vec![data.len()];
        let id = graph.create_value(DataType::Int64, static_shape(shape.iter().copied()));
        let bytes = data.iter().copied().flat_map(i64::to_le_bytes).collect();
        graph.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(DataType::Int64, shape, bytes).into()),
        );
        id
    };
    let reshape = constant(&[0, count as i64, 4]);
    let axes = constant(&[-2]);
    let mut node = Node::new(
        NodeId(0),
        if q8 { OP } else { HALF_OP },
        vec![Some(activation), Some(weights)],
        vec![projected],
    );
    node.set_domain(RUNTIME_DOMAIN);
    node.version = Some(1);
    node.attributes
        .insert("shape".into(), Attribute::Ints(vec![columns as i64, 256]));
    if q8 {
        node.attributes.insert(
            "format".into(),
            Attribute::String(Format::Q8_0.name().into()),
        );
    } else {
        node.attributes
            .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
    }
    graph.insert_node(node);
    graph.insert_node(Node::new(
        NodeId(1),
        "Sigmoid",
        vec![Some(projected)],
        vec![gate],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "Mul",
        vec![Some(gate), Some(streams)],
        vec![product],
    ));
    graph.insert_node(Node::new(
        NodeId(3),
        "Reshape",
        vec![Some(product), Some(reshape)],
        vec![grouped],
    ));
    let mut mean = Node::new(
        NodeId(4),
        "ReduceMean",
        vec![Some(grouped), Some(axes)],
        vec![output],
    );
    mean.attributes.insert("keepdims".into(), Attribute::Int(0));
    graph.insert_node(mean);
    graph.add_output(output);

    (graph, projected)
}

fn sliced_tail(
    rows: usize,
    swish: bool,
    width: usize,
    dtype: nxrt_ir::DataType,
) -> (nxrt_ir::Graph, nxrt_ir::ValueId) {
    use crate::drift::graph::stream_calls::{Slices, UpdatePorts};
    use nxrt_ir::{DataType, static_shape};
    let (mut graph, _) = stream_projection_graph(rows, 4, dtype);
    graph.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
    let normalized = graph.remove_input(0);
    let original = graph.inputs()[1];
    let block = graph.remove_output(0);
    let input = graph.create_value(DataType::Float32, static_shape([rows, width]));
    let gate = graph.create_value(DataType::Float32, static_shape([rows, 4]));
    let output = graph.create_value(DataType::Float32, static_shape([rows, 16]));
    graph.add_input(input);
    graph.insert_node(
        Slices {
            input,
            normalized,
            gate,
            divisor_bits: i64::from(4f32.to_bits()),
            multiplier_bits: i64::from(2f32.to_bits()),
            swish: i64::from(swish),
        }
        .into_node(),
    );
    graph.insert_node(
        UpdatePorts {
            original,
            block,
            gates: gate,
            other: None,
            output,
            order: 1,
        }
        .into_node(),
    );
    graph.add_output(output);
    (graph, gate)
}

#[test]
fn stream_slices_redirect_only_private_exact_rows() -> anyhow::Result<()> {
    for rows in [1, 2, 3, 4] {
        let (mut graph, gate) = sliced_tail(rows, true, 260, nxrt_ir::DataType::BFloat16);
        assert_eq!(prologue_ports(&graph)?, [(3, 1), (3, 1)]);
        graph.add_output(gate);
        assert_eq!(prologue_ports(&graph)?.len(), 3);
        let (padded, _) = sliced_tail(rows, true, 264, nxrt_ir::DataType::BFloat16);
        assert_eq!(prologue_ports(&padded)?.len(), 3);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_stream_slices_follow_each_projection_row() -> anyhow::Result<()> {
    let device = metal_device()?;
    for rows in [1, 2, 3, 4] {
        use nxrt_ir::DataType;
        for (swish, dtype) in [
            (false, DataType::BFloat16),
            (true, DataType::BFloat16),
            (true, DataType::Uint8),
            (true, DataType::Float16),
        ] {
            let (mut graph, gate) = sliced_tail(rows, swish, 260, dtype);
            let fused = crate::drift::graph::compile(&device, &graph)?;
            let mut limited = device.api().clone();
            limited.test_workgroup_limit = rows as u32 * 64;
            let restricted = Device::open_device(limited, 0)?;
            let uncached = crate::drift::graph::compile(&restricted, &graph)?;
            #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
            let saved = graph.clone();
            graph.add_output(gate);
            let reference = crate::drift::graph::compile(&device, &graph)?;
            let weights = stream_weights(16, dtype)
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect();
            let mut values = vec![
                weights,
                (0..rows * 16).map(|i| (i % 11) as f32 - 4.).collect(),
                (0..rows * 260).map(|i| (i as f32 - 350.) / 50.).collect(),
                vec![f32::NAN; rows * 16],
                vec![f32::NAN; rows * 16],
                vec![f32::NAN; rows * 4],
            ];
            host_run(&reference, &mut values, &[0, 1, 2], &[4, 5])?;
            #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
            let fallback = {
                let saved = crate::drift::graph::replay::planned_with_inputs(
                    saved,
                    "StreamTail",
                    &[
                        &float_bytes(&values[0]),
                        &float_bytes(&values[1]),
                        &float_bytes(&values[2]),
                    ],
                )?;
                let mut minimal = device.api().clone();
                minimal.test_workgroup_limit = 0;
                crate::drift::graph::compile(&Device::open_device(minimal, 0)?, &saved)?
            };
            for exe in [
                &fused,
                &uncached,
                #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
                &fallback,
            ] {
                values[3].fill(f32::NAN);
                host_run(exe, &mut values, &[0, 1, 2], &[3])?;
                for (actual, expected) in values[3].iter().zip(&values[4]) {
                    assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn tiled_projection_checks_workgroup_limits() -> anyhow::Result<()> {
    use nxrt_ir::DataType;
    for dtype in [DataType::BFloat16, DataType::Float16, DataType::Uint8] {
        let (graph, _) = stream_projection_graph(4, 4, dtype);
        let compile = |api| {
            let device = Device::open_device(api, 0)?;
            crate::drift::graph::compile(&device, &graph)?;
            Ok(())
        };
        use super::super::record_shader_ports_with_limits as ports;
        assert_eq!(ports::<128, 256>(compile)?, [(3, 1)]);
        for separate in [ports::<128, 255>(compile)?, ports::<64, 256>(compile)?] {
            assert_eq!(separate, [(2, 1), (2, 1)]);
        }
    }
    Ok(())
}

#[test]
fn single_row_projection_checks_scratch() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, NodeId};
    for dtype in [DataType::BFloat16, DataType::Float16, DataType::Uint8] {
        for streams in [2, 4] {
            let (graph, _) = stream_projection_graph(1, streams, dtype);
            let session = nxrt_ir::pattern::MatchSession::new(&graph)?;
            let (tail, _) = crate::drift::stream_writeback::projection_tail(
                &graph,
                &session,
                graph.node(NodeId(4)),
            )
            .expect("eligible stream tail");
            let fits = |threads, bytes| {
                tail.supports(&mldrift_sys::v5::NxrtDriftDeviceInfo {
                    max_threads_per_group: threads,
                    max_group_size: [threads, 1, 1],
                    max_workgroup_bytes: bytes,
                    capabilities: u64::from(mldrift_sys::v5::NXRT_DRIFT_FFI_SUBGROUP_32),
                    subgroup_width: 32,
                    max_buffer_arguments: 31,
                })
            };
            assert!(fits(128, 64));
            if streams == 4 && dtype != DataType::Uint8 {
                assert!(fits(32, 0));
                assert!(!fits(31, 64));
            } else if streams == 2 && dtype == DataType::Uint8 {
                assert!(fits(128, 32));
                assert!(!fits(128, 31));
            } else {
                assert!(!fits(128, 63));
            }
        }
    }
    Ok(())
}

fn stream_weights(columns: usize, dtype: nxrt_ir::DataType) -> Vec<u8> {
    use nxrt_ir::DataType;
    let q8 = dtype == DataType::Uint8;
    (0..columns)
        .flat_map(|column| {
            let w = (column as f32 - 3.0) / 256.0;
            if q8 {
                let mut block = [(column as i8 - 3) as u8; 34];
                block[..2]
                    .copy_from_slice(&half::f16::from_f32(1.0 / 256.0).to_bits().to_le_bytes());
                return block.repeat(8);
            }
            let bits = if dtype == DataType::BFloat16 {
                half::bf16::from_f32(w).to_bits()
            } else {
                half::f16::from_f32(w).to_bits()
            };
            bits.to_le_bytes().repeat(256)
        })
        .collect()
}

fn check_stream_projection(device: &Device, rows: usize, count: usize) -> anyhow::Result<()> {
    use nxrt_ir::{DataType, NodeId};
    let columns = count * 4;
    let activation_values: Vec<_> = (0..rows * 256)
        .map(|i| (i / 256 + 1) as f32 * 0.25)
        .collect();
    let stream_values: Vec<_> = (0..rows * columns).map(|i| (i % 13) as f32 - 6.).collect();
    let x = shared(device, &activation_values)?;
    let residual = shared(device, &stream_values)?;
    for dtype in [DataType::BFloat16, DataType::Float16, DataType::Uint8] {
        let (mut graph, projected) = stream_projection_graph(rows, count, dtype);
        let weights_bytes = stream_weights(columns, dtype);
        let mut weights = device.allocate(weights_bytes.len(), true)?;
        weights.host_bytes()?.copy_from_slice(&weights_bytes);
        let mut y = device.allocate(16 * rows, true)?;
        let mut projection = device.allocate(4 * rows * columns, true)?;
        let expected_projection: Vec<_> = (0..rows * columns)
            .map(|i| ((i % columns) as f32 - 3.0) * activation_values[(i / columns) * 256])
            .collect();
        let expected: Vec<_> = (0..rows * 4)
            .map(|i| {
                (0..count)
                    .map(|s| {
                        let index = (i / 4 * count + s) * 4 + i % 4;
                        stream_values[index] / (1.0 + (-expected_projection[index]).exp())
                    })
                    .sum::<f32>()
                    / count as f32
            })
            .collect();

        for shared in [false, true] {
            if shared {
                graph.add_output(projected);
            }
            let session = nxrt_ir::pattern::MatchSession::new(&graph)?;
            let matches = crate::drift::stream_writeback::projection_tail(
                &graph,
                &session,
                graph.node(NodeId(4)),
            )
            .is_some();
            assert_eq!(matches, !shared && rows <= 4);
            if matches {
                super::super::assert_single_shader(&graph)?;
            }
            #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
            let graph = if matches {
                crate::drift::graph::replay::planned_with_inputs(
                    graph.clone(),
                    "StreamTail",
                    &[
                        &float_bytes(&activation_values),
                        &weights_bytes,
                        &float_bytes(&stream_values),
                    ],
                )?
            } else {
                graph.clone()
            };
            let executable = crate::drift::graph::compile(device, &graph)?;
            let mut outputs = vec![y.span(0..16 * rows)?];
            if shared {
                outputs.push(projection.span(0..4 * rows * columns)?);
            }
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &[
                    x.span(0..1024 * rows)?,
                    weights.span(0..weights_bytes.len())?,
                    residual.span(0..4 * rows * columns)?,
                ],
                outputs: &outputs,
            }])?;
            assert!(max_abs_difference(y.host_bytes()?, &expected) < 1e-5);
            if shared {
                assert_eq!(
                    max_abs_difference(projection.host_bytes()?, &expected_projection),
                    0.0
                );
            }
        }
    }
    Ok(())
}

pub(in crate::drift) fn plain_rms_gate_graph() -> (nxrt_ir::Graph, nxrt_ir::ValueId) {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let shape = static_shape([1, 1, 2, 128]);
    let x = graph.create_value(DataType::Float32, shape.clone());
    let scale = graph.create_value(DataType::Float32, static_shape([128]));
    let gate = graph.create_value(DataType::Float32, shape.clone());
    let normalized = graph.create_value(DataType::Float32, shape.clone());
    let activation = graph.create_value(DataType::Float32, shape.clone());
    let output = graph.create_value(DataType::Float32, shape);
    for input in [x, scale, gate] {
        graph.add_input(input);
    }
    for (id, op, inputs, output) in [
        (0, "RMSNormalization", vec![x, scale], normalized),
        (1, "Sigmoid", vec![gate], activation),
        (2, "Mul", vec![normalized, activation], output),
    ] {
        graph.insert_node(Node::new(
            NodeId(id),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![output],
        ));
    }
    graph.add_output(output);
    (graph, normalized)
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_gated_rms_matches_observable_intermediate() -> anyhow::Result<()> {
    let device = metal_device()?;
    let (mut graph, normalized) = plain_rms_gate_graph();
    let fused = crate::drift::graph::compile(&device, &graph)?;
    graph.add_output(normalized);
    let reference = crate::drift::graph::compile(&device, &graph)?;

    let mut values = vec![
        (0..256).map(|i| (i % 23) as f32 / 13.0 - 0.8).collect(),
        (0..128).map(|i| 0.5 + (i % 7) as f32 / 11.0).collect(),
        (0..256).map(|i| (i % 61) as f32 / 9.0 - 4.0).collect(),
        vec![0.0; 256],
        vec![0.0; 256],
        vec![0.0; 256],
    ];
    host_run(&fused, &mut values, &[0, 1, 2], &[3])?;
    host_run(&reference, &mut values, &[0, 1, 2], &[4, 5])?;
    assert_eq!(values[3], values[4]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_orders_shared_and_reused_intermediates() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let shape = static_shape([4, 4]);
    let input = graph.create_value(DataType::Float32, shape.clone());
    let permutation = graph.create_value(DataType::Float32, shape.clone());
    graph.add_input(input);
    graph.add_input(permutation);

    let mut a = input;
    let mut b = input;
    let mut node = 0;
    for i in 0..143 {
        let next = graph.create_value(DataType::Float32, shape.clone());
        let branch = if i % 3 == 0 { &mut b } else { &mut a };
        graph.insert_node(Op::MatMul.node(node, vec![*branch, permutation], next));
        *branch = next;
        node += 1;
    }
    let output = graph.create_value(DataType::Float32, shape);
    graph.insert_node(Op::Add.node(node, vec![a, b], output));
    graph.add_output(output);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        (0..16).map(|i| i as f32).collect(),
        vec![
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        vec![0.0; 16],
    ];
    host_run(&executable, &mut values, &[0, 1], &[2])?;
    // The 48-step branch returns its input. The 95-step branch shifts
    // the first three columns twice.
    let expected: Vec<_> = values[0]
        .chunks_exact(4)
        .flat_map(|row| {
            [
                row[0] + row[1],
                row[1] + row[2],
                row[2] + row[0],
                2.0 * row[3],
            ]
        })
        .collect();
    assert_eq!(values[2], expected);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_flat_rms_matches_observable_grouped_norm() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_value(DataType::Float32, static_shape([1, 256]));
    let scale = graph.create_value(DataType::Float32, static_shape([2, 128]));
    let groups = graph.create_value(DataType::Float32, static_shape([1, 2, 128]));
    let norm = graph.create_value(DataType::Float32, static_shape([1, 2, 128]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 256]));
    for input in [x, scale] {
        graph.add_input(input);
    }
    let mut shape = |dims: &[i64]| {
        let value = graph.create_value(DataType::Int64, static_shape([dims.len()]));
        let data = dims.iter().flat_map(|dim| dim.to_le_bytes()).collect();
        graph.set_initializer(
            value,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![dims.len()],
                data,
            ))),
        );
        value
    };
    let grouped_shape = shape(&[1, 2, 128]);
    let flat_shape = shape(&[1, 256]);
    for (id, op, inputs, output) in [
        (0, "Reshape", [x, grouped_shape], groups),
        (1, "RMSNormalization", [groups, scale], norm),
        (2, "Reshape", [norm, flat_shape], output),
    ] {
        let mut node = Node::new(
            NodeId(id),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![output],
        );
        if op == "RMSNormalization" {
            node.attributes.insert("axis".into(), Attribute::Int(-1));
        }
        graph.insert_node(node);
    }
    graph.add_output(output);
    let fused = crate::drift::graph::compile(&device, &graph)?;
    graph.add_output(norm);
    let reference = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        (0..256).map(|i| (i % 23) as f32 / 13.0 - 0.8).collect(),
        (0..256).map(|i| 0.5 + (i % 7) as f32 / 11.0).collect(),
        vec![0.0; 256],
        vec![0.0; 256],
        vec![0.0; 256],
    ];
    host_run(&fused, &mut values, &[0, 1], &[2])?;
    host_run(&reference, &mut values, &[0, 1], &[3, 4])?;
    for (&actual, &expected) in values[2].iter().zip(&values[3]) {
        assert!((actual - expected).abs() <= 2e-6 * (1.0 + expected.abs()));
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_pairs_stream_projection_slices() -> anyhow::Result<()> {
    check_projection_slices(Some(metal_device()?))
}

#[test]
fn stream_fuses_complementary_projection_slices() -> anyhow::Result<()> {
    check_projection_slices(None)
}

fn check_projection_slices(device: Option<Device>) -> anyhow::Result<()> {
    for rows in [1, 3] {
        for swish in [false, true] {
            check_projection_rows(device.as_ref(), rows, swish)?;
        }
    }
    Ok(())
}

fn check_projection_rows(device: Option<&Device>, rows: usize, swish: bool) -> anyhow::Result<()> {
    use nxrt_ir::graph_rewrite::OptimizationPass;
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let shape = |width| {
        if rows == 1 {
            static_shape([width])
        } else {
            static_shape([1, rows, width])
        }
    };
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let input = graph.create_value(DataType::Float32, shape(12));
    graph.add_input(input);
    let mut constant = |dtype, dims: Vec<usize>, bytes| {
        let id = graph.create_value(dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, bytes))),
        );
        id
    };
    let zero = constant(DataType::Int64, vec![1], 0i64.to_le_bytes().to_vec());
    let eight = constant(DataType::Int64, vec![1], 8i64.to_le_bytes().to_vec());
    let twelve = constant(DataType::Int64, vec![1], 12i64.to_le_bytes().to_vec());
    let axis = constant(DataType::Int64, vec![1], (-1i64).to_le_bytes().to_vec());
    let divisor = constant(DataType::Float32, vec![], 4f32.to_le_bytes().to_vec());
    let multiplier = constant(DataType::Float32, vec![], 2f32.to_le_bytes().to_vec());
    let low = graph.create_value(DataType::Float32, shape(8));
    let low_scaled = graph.create_value(DataType::Float32, shape(8));
    let activated = graph.create_value(DataType::Float32, shape(8));
    let high = graph.create_value(DataType::Float32, shape(4));
    let high_scaled = graph.create_value(DataType::Float32, shape(4));
    let sig = graph.create_value(DataType::Float32, shape(4));
    let gate = graph.create_value(DataType::Float32, shape(4));
    for (i, (op, inputs, output)) in [
        ("Slice", vec![input, zero, eight, axis], low),
        ("Div", vec![low, divisor], low_scaled),
        ("Swish", vec![low_scaled], activated),
        ("Slice", vec![input, eight, twelve, axis], high),
        ("Div", vec![high, divisor], high_scaled),
        ("Sigmoid", vec![high_scaled], sig),
        ("Mul", vec![sig, multiplier], gate),
    ]
    .into_iter()
    .enumerate()
    {
        if !swish && op == "Swish" {
            continue;
        }
        graph.insert_node(Node::new(
            NodeId(i as u32),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![output],
        ));
    }
    let normalized = if swish { activated } else { low_scaled };
    graph.add_output(normalized);
    graph.add_output(gate);
    let pass = crate::drift::stream_writeback::FuseProjectionSlices;
    let replacements = pass.closed_replacements(&graph)?;
    assert_eq!(replacements.len(), 1);
    assert_eq!(
        replacements[0].replacement.domain(),
        crate::drift::DRIFT_DOMAIN
    );
    assert_eq!(
        replacements[0].replacement.op_type,
        crate::drift::stream_writeback::PROJECTION_SLICES_OP
    );
    assert_eq!(
        replacements[0]
            .replacement
            .output_values()
            .collect::<Vec<_>>(),
        [normalized, gate]
    );
    let mut observable = graph.clone();
    observable.add_output(low);
    assert!(pass.closed_replacements(&observable)?.is_empty());
    let Some(device) = device else {
        return super::super::assert_single_shader(&graph);
    };
    #[cfg(feature = "fusion-ablation")]
    let graph = crate::drift::graph::replay::planned(graph, "StreamProjectionSlices")?;
    let fused = crate::drift::graph::compile(device, &graph)?;
    let reference = crate::drift::graph::compile(device, &observable)?;
    let mut values = vec![
        (0..12 * rows).map(|i| (i as f32 - 5.0) * 0.71).collect(),
        vec![0.0; 8 * rows],
        vec![0.0; 4 * rows],
        vec![0.0; 8 * rows],
        vec![0.0; 4 * rows],
        vec![0.0; 8 * rows],
    ];
    host_run(&fused, &mut values, &[0], &[1, 2])?;
    host_run(&reference, &mut values, &[0], &[3, 4, 5])?;
    for (&actual, &expected) in values[1]
        .iter()
        .chain(&values[2])
        .zip(values[3].iter().chain(&values[4]))
    {
        assert!((actual - expected).abs() <= 2e-6 * (1.0 + expected.abs()));
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_flat_tail_state_reuse_and_reset() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let past = graph.create_value(DataType::Float32, static_shape([1, 4, 256]));
    let next = graph.create_value(DataType::Float32, static_shape([1, 1, 256]));
    let joined = graph.create_value(DataType::Float32, static_shape([1, 5, 256]));
    let present = graph.create_value(DataType::Float32, static_shape([1, 4, 256]));
    graph
        .value_mut(past)
        .set_name(Some("past_state.0.tail".into()));
    graph
        .value_mut(present)
        .set_name(Some("present_state.0.tail".into()));
    graph.add_input(past);
    graph.add_input(next);
    graph.add_output(present);
    let mut cat = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past), Some(next)],
        vec![joined],
    );
    cat.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(cat);
    let mut constant = |n: i64| {
        let id = graph.create_value(DataType::Int64, static_shape([1]));
        let data = TensorData::from_raw(DataType::Int64, vec![1], n.to_le_bytes().to_vec());
        graph.set_initializer(id, WeightRef::Inline(data.into()));
        Some(id)
    };
    let slice_inputs = vec![Some(joined), constant(1), constant(5), constant(1)];
    graph.insert_node(Node::new(NodeId(1), "Slice", slice_inputs, vec![present]));
    let left = crate::drift::graph::compile(&device, &graph)?;
    let right = crate::drift::graph::compile(&device, &graph)?;
    assert_eq!(left.inputs[0].shape(), [1, 1, 1, 1024]);
    assert_eq!(left.outputs[0].shape(), [1, 1, 1, 1024]);

    let step = |exec: &Executable, past: Vec<f32>, row: Vec<f32>| -> anyhow::Result<Vec<f32>> {
        let mut expected = past[256..].to_vec();
        expected.extend_from_slice(&row);
        let mut io = vec![past, row, vec![0.; 1024]];
        host_run(exec, &mut io, &[0, 1], &[2])?;
        let output = io.pop().unwrap();
        assert_eq!(output, expected);
        Ok(output)
    };
    let seed: Vec<_> = (0..1024).map(|i| i as f32).collect();
    let row: Vec<_> = (1024..1280).map(|i| i as f32).collect();
    let first = step(&left, seed.clone(), row.clone())?;
    step(&right, vec![-1.; 1024], vec![-2.; 256])?;
    step(&left, first.clone(), vec![17.; 256])?;
    assert_eq!(step(&left, seed, row)?, first);
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_prologue_fusions() -> anyhow::Result<()> {
    let device = metal_device()?;
    check_ngram_hash(Some(&device))?;
    check_ngram_gate_and_residual(Some(&device))
}

#[test]
fn ngram_hash_fuses_history_and_indices() -> anyhow::Result<()> {
    check_ngram_hash(None)
}

#[test]
fn ngram_gate_and_residual_each_fuse_with_grouped_rms() -> anyhow::Result<()> {
    check_ngram_gate_and_residual(None)
}

pub(super) fn prologue_ports(graph: &nxrt_ir::Graph) -> anyhow::Result<Vec<(usize, usize)>> {
    super::super::record_shader_ports(|api| {
        let device = Device::open_device(api, 0)?;
        crate::drift::graph::compile(&device, graph)?;
        Ok(())
    })
}

#[test]
fn multirow_stream_mix_uses_one_shader() -> anyhow::Result<()> {
    super::super::assert_single_shader(&multirow_mix())
}

fn multirow_mix() -> nxrt_ir::Graph {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};
    let mut g = ir();
    g.set_opset_import("", 29);
    let [projection, input, gate, product] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 3, 8])));
    g.add_input(projection);
    g.add_input(input);
    let grouped = g.create_value(DataType::Float32, static_shape([1, 3, 2, 4]));
    let output = g.create_value(DataType::Float32, static_shape([1, 3, 4]));
    let shape = super::rotary::add_i64(&mut g, &[0, 0, 2, 4]);
    let axes = super::rotary::add_i64(&mut g, &[-2]);
    for (op, inputs, out) in [
        ("Sigmoid", vec![projection], gate),
        ("Mul", vec![input, gate], product),
        ("Reshape", vec![product, shape], grouped),
        ("ReduceMean", vec![grouped, axes], output),
    ] {
        let mut n = Node::new(
            NodeId(0),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![out],
        );
        if op == "ReduceMean" {
            n.attributes.insert("keepdims".into(), Attribute::Int(0));
        }
        g.insert_node(n);
    }
    g.add_output(output);
    g
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_multirow_stream_mix_matches_scalar_mean() -> anyhow::Result<()> {
    let device = metal_device()?;
    let exec = crate::drift::graph::compile(&device, &multirow_mix())?;
    let mut values = vec![
        (0..24).map(|i| i as f32 / 4. - 3.).collect(),
        (0..24).map(|i| i as f32 - 10.).collect(),
        vec![f32::NAN; 12],
    ];
    host_run(&exec, &mut values, &[0, 1], &[2])?;
    for (i, actual) in values[2].iter().enumerate() {
        let j = i / 4 * 8 + i % 4;
        let gated = |at: usize| values[1][at] as f64 / (1. + (-(values[0][at] as f64)).exp());
        let expected = (gated(j) + gated(j + 4)) * 0.5;
        assert!((*actual as f64 - expected).abs() < 2e-6);
    }
    Ok(())
}
