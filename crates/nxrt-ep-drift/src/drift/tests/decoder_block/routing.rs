use super::*;

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_router_preserves_ties_and_denominator_floor() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    for (rows, floor, expected_weight) in [
        (1, 0.125_f32, 0.0625),
        (1, 0.015625_f32, 0.25),
        (2, 0.125_f32, 0.0625),
        (2, 0.015625_f32, 0.25),
    ] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let scores = graph.create_value(DataType::Float32, static_shape([rows, 128]));
        let probs = graph.create_value(DataType::Float32, static_shape([rows, 128]));
        let selected = graph.create_value(DataType::Float32, static_shape([rows, 4]));
        let indices = graph.create_value(DataType::Int64, static_shape([rows, 4]));
        let sum = graph.create_value(DataType::Float32, static_shape([rows, 1]));
        let denominator = graph.create_value(DataType::Float32, static_shape([rows, 1]));
        let weights = graph.create_value(DataType::Float32, static_shape([rows, 4]));
        let mut scalar = |dtype, dims: Vec<usize>, data: Vec<u8>| {
            let value = graph.create_value(dtype, static_shape(dims.iter().copied()));
            graph.set_initializer(
                value,
                WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, data))),
            );
            value
        };
        let k = scalar(DataType::Int64, vec![1], 4_i64.to_le_bytes().to_vec());
        let axis = scalar(DataType::Int64, vec![1], 1_i64.to_le_bytes().to_vec());
        let min = scalar(DataType::Float32, vec![], floor.to_le_bytes().to_vec());
        graph.add_input(scores);
        graph.add_output(weights);
        graph.add_output(indices);
        for (op, inputs, outputs) in [
            ("Softmax", vec![Some(scores)], vec![probs]),
            ("TopK", vec![Some(probs), Some(k)], vec![selected, indices]),
            ("ReduceSum", vec![Some(selected), Some(axis)], vec![sum]),
            ("Clip", vec![Some(sum), Some(min)], vec![denominator]),
            (
                "Div",
                vec![Some(selected), Some(denominator)],
                vec![weights],
            ),
        ] {
            let mut node = Node::new(NodeId(0), op, inputs, outputs);
            if op == "ReduceSum" {
                node.attributes.insert("keepdims".into(), Attribute::Int(1));
            }
            graph.insert_node(node);
        }
        #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
        let graph = crate::drift::graph::replay::planned(graph, "NormalizedRouter")?;
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let mut samples = vec![0.0; rows * 128];
        let mut expected_weights = vec![expected_weight; 4];
        let mut expected_indices = vec![0, 1, 2, 3];
        if rows == 2 {
            samples[128..].fill(f32::NEG_INFINITY);
            let other_indices = [17, 34, 89, 123];
            for index in other_indices {
                samples[128 + index] = 0.0;
            }
            expected_weights.extend([0.25; 4]);
            expected_indices.extend(other_indices);
        }
        let x = shared(&device, &samples)?;
        let mut weights = device.allocate(rows * 16, true)?;
        let mut indices = device.allocate(rows * 32, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[x.span(0..rows * 512)?],
            outputs: &[weights.span(0..rows * 16)?, indices.span(0..rows * 32)?],
        }])?;
        assert_eq!(
            max_abs_difference(weights.host_bytes()?, &expected_weights),
            0.0
        );
        for (bytes, expected) in indices.host_bytes()?.chunks_exact(8).zip(expected_indices) {
            assert_eq!(
                i64::from_le_bytes(bytes.try_into().unwrap()),
                expected as i64
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_parallel_topk_preserves_payloads_and_ties() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let cases = [
        (256, 9, 0),
        (512, 512, 0),
        (1030, 65, 0),
        (1030, 65, 37),
        (513, 640, 127),
        (1057, 512, 0),
        // A short run can displace any of the first K sorted lanes.
        // Cover K at and above the size of the sorted block, plus
        // both sides of the one-subgroup limit on the extra scores.
        (529, 127, 2),
        (1025, 512, 2),
        (1025, 1024, 2),
        (1056, 1024, 2),
        (1056, 1025, 2),
        (1057, 512, 2),
        (2048, 2048, 0),
        (4099, 5, 0),
        (32768, 31, 0),
        (65_536, 4, 0),
        (65_537, 32, 0),
        (65_537, 33, 0),
        (66_000, 17, 123),
        (248077, 30, 0),
    ];
    // Exercise both sides of the first subgroup boundary and the
    // transition to a second 1,024-element block with the same graph.
    let prefixes = [0, 1, 31, 32, 33, 511, 512, 513, 1024, 1025];
    for ((channels, count, pad), prefix) in cases
        .into_iter()
        .map(|case| (case, None))
        .chain(prefixes.map(|n| ((1056, 512, 1), Some(n))))
    {
        let mut samples = vec![0_f32; channels];
        if channels > 256 {
            for (index, score) in samples.iter_mut().enumerate() {
                *score = ((index * 73 % 101) as f32 - 50.0) / 32.0;
            }
        }
        samples[1] = -0.0;
        samples[31] = f32::INFINITY;
        samples[41] = f32::NEG_INFINITY;
        samples[129] = f32::from_bits(0x7fc00003);
        samples[130] = f32::from_bits(0xffc00003);
        samples[131] = f32::INFINITY;
        samples[159] = f32::from_bits(0x7fc00003);
        samples[channels - 1] = f32::from_bits(u32::MAX);
        if let Some(n) = prefix {
            samples[..n].fill(1.0);
            samples[n..].fill(f32::NEG_INFINITY);
        } else if pad == 2 {
            // Include ties with the sorted block and with the padded suffix.
            samples[channels - 1] = f32::from_bits(0x7fc00003);
            samples[channels - 2] = f32::from_bits(0xffc00003);
        } else if pad != 0 {
            samples.fill(f32::NEG_INFINITY);
            samples[5] = f32::from_bits(0xffc00003);
            samples[7] = 1.0;
            samples[31] = 1.0;
        }
        let input_buffer = shared(&device, &samples)?;
        // The unaligned 513-score row needs every padded rank. Preserve
        // signed zero and order it against negative infinity and NaNs.
        let fill_value = if count > channels {
            -0.0_f32
        } else {
            f32::NEG_INFINITY
        };
        samples.resize(channels + pad, fill_value);

        for largest in [false, true] {
            let mut graph = ir();
            let scores = graph.create_value(DataType::Float32, static_shape([1, channels]));
            let k = graph.create_value(DataType::Int64, static_shape([1]));
            let selected = graph.create_value(DataType::Float32, static_shape([1, count]));
            let indices = graph.create_value(DataType::Int64, static_shape([1, count]));
            graph.set_initializer(
                k,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    (count as i64).to_le_bytes().to_vec(),
                ))),
            );
            graph.add_input(scores);
            let scores = if pad == 0 {
                scores
            } else {
                let pads = graph.create_value(DataType::Int64, static_shape([4]));
                let fill = graph.create_value(DataType::Float32, static_shape([]));
                let padded =
                    graph.create_value(DataType::Float32, static_shape([1, channels + pad]));
                graph.set_initializer(
                    pads,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Int64,
                        vec![4],
                        [0i64, 0, 0, pad as i64]
                            .into_iter()
                            .flat_map(i64::to_le_bytes)
                            .collect(),
                    ))),
                );
                graph.set_initializer(
                    fill,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Float32,
                        vec![],
                        fill_value.to_le_bytes().to_vec(),
                    ))),
                );
                graph.insert_node(Node::new(
                    NodeId(1),
                    "Pad",
                    vec![Some(scores), Some(pads), Some(fill)],
                    vec![padded],
                ));
                padded
            };
            graph.add_output(selected);
            graph.add_output(indices);
            let mut topk = Node::new(
                NodeId(0),
                "TopK",
                vec![Some(scores), Some(k)],
                vec![selected, indices],
            );
            topk.attributes
                .insert("largest".into(), Attribute::Int(i64::from(largest)));
            graph.insert_node(topk);

            #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
            let graph = if pad == 37 || pad == 127 || prefix == Some(1025) {
                crate::drift::graph::replay::planned(graph, "PaddedTopK")?
            } else {
                graph
            };
            let executable = crate::drift::graph::compile(&device, &graph)?;
            let mut selected = device.allocate(count * 4, true)?;
            let mut indices = device.allocate(count * 8, true)?;
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &[input_buffer.span(0..channels * 4)?],
                outputs: &[selected.span(0..count * 4)?, indices.span(0..count * 8)?],
            }])?;
            let mut expected: Vec<_> = (0..samples.len()).collect();
            expected.sort_by(|&a, &b| {
                let order = samples[a].total_cmp(&samples[b]);
                (if largest { order.reverse() } else { order }).then(a.cmp(&b))
            });
            for ((value, index), expected) in selected
                .host_bytes()?
                .chunks_exact(4)
                .zip(indices.host_bytes()?.chunks_exact(8))
                .zip(expected)
            {
                assert_eq!(
                    i64::from_le_bytes(index.try_into().unwrap()),
                    expected as i64
                );
                assert_eq!(
                    u32::from_le_bytes(value.try_into().unwrap()),
                    samples[expected].to_bits()
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_topk_reorders_local_indices() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;
    let device = metal_device()?;
    // Descending scores pick [255, 254, ...]. Reorder that row and
    // verify both the original IDs and their positions in the first TopK.
    let samples: Vec<_> = (0..256).map(|i| i as f32).collect();
    let input = shared(&device, &samples)?;
    for (count, n) in [(1, 1), (9, 5), (20, 20), (31, 31), (32, 32), (33, 17)] {
        for largest in [true, false] {
            let mut graph = ir();
            let scores = graph.create_value(DataType::Float32, static_shape([1, 256]));
            graph.add_input(scores);
            let mut select = |id, source, dtype, k: usize, largest: bool| {
                let take = graph.create_value(DataType::Int64, static_shape([1]));
                graph.set_initializer(
                    take,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Int64,
                        vec![1],
                        (k as i64).to_le_bytes().to_vec(),
                    ))),
                );
                let values = graph.create_value(dtype, static_shape([1, k]));
                let positions = graph.create_value(DataType::Int64, static_shape([1, k]));
                let mut order = Node::new(
                    NodeId(id),
                    "TopK",
                    vec![Some(source), Some(take)],
                    vec![values, positions],
                );
                order
                    .attributes
                    .insert("largest".into(), Attribute::Int(i64::from(largest)));
                graph.insert_node(order);
                (values, positions)
            };
            let (_, ids) = select(0, scores, DataType::Float32, count, true);
            let (ranked, positions) = select(1, ids, DataType::Int64, n, largest);
            graph.add_output(ranked);
            graph.add_output(positions);
            let executable = crate::drift::graph::compile(&device, &graph)?;
            let mut ranked = device.allocate(n * 8, true)?;
            let mut positions = device.allocate(n * 8, true)?;
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &[input.span(0..256 * 4)?],
                outputs: &[ranked.span(0..n * 8)?, positions.span(0..n * 8)?],
            }])?;
            for (i, (value, position)) in ranked
                .host_bytes()?
                .chunks_exact(8)
                .zip(positions.host_bytes()?.chunks_exact(8))
                .enumerate()
            {
                let expected = if largest { i } else { count - 1 - i } as i64;
                assert_eq!(i64::from_le_bytes(position.try_into().unwrap()), expected);
                assert_eq!(
                    i64::from_le_bytes(value.try_into().unwrap()),
                    255 - expected
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_extrema() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;
    let device = metal_device()?;
    let mut graph = ir();
    let input = graph.create_value(DataType::Int64, static_shape([2, 3]));
    let axis = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_initializer(
        axis,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            (-1_i64).to_le_bytes().to_vec(),
        ))),
    );
    let maximum = graph.create_value(DataType::Int64, static_shape([2]));
    let minimum = graph.create_value(DataType::Int64, static_shape([2]));
    graph.add_input(input);
    for (id, op, out) in [(0, "ReduceMax", maximum), (1, "ReduceMin", minimum)] {
        let mut node = Node::new(NodeId(id), op, vec![Some(input), Some(axis)], vec![out]);
        node.attributes.insert("keepdims".into(), Attribute::Int(0));
        graph.insert_node(node);
        graph.add_output(out);
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let samples = [i64::MIN, 1_i64 << 45, (1_i64 << 45) + 7, -1, -5, i64::MAX];
    let mut input = device.allocate(48, true)?;
    let mut maximum = device.allocate(16, true)?;
    let mut minimum = device.allocate(16, true)?;
    for (bytes, value) in input.host_bytes()?.chunks_exact_mut(8).zip(samples) {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[input.span(0..48)?],
        outputs: &[maximum.span(0..16)?, minimum.span(0..16)?],
    }])?;
    for (output, expected) in [
        (&mut maximum, [samples[2], samples[5]]),
        (&mut minimum, [samples[0], samples[4]]),
    ] {
        for (bytes, value) in output.host_bytes()?.chunks_exact(8).zip(expected) {
            assert_eq!(i64::from_le_bytes(bytes.try_into().unwrap()), value);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_prefix_sum() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;
    let device = metal_device()?;
    let mut graph = ir();
    let input = graph.create_value(DataType::Int64, static_shape([2, 4]));
    let axis = graph.create_value(DataType::Int64, static_shape([]));
    graph.set_initializer(
        axis,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![],
            (-1_i64).to_le_bytes().to_vec(),
        ))),
    );
    let sums = graph.create_value(DataType::Int64, static_shape([2, 4]));
    let result = graph.create_value(DataType::Int64, static_shape([2, 4]));
    graph.add_input(input);
    graph.add_output(result);
    graph.insert_node(Node::new(
        NodeId(0),
        "CumSum",
        vec![Some(input), Some(axis)],
        vec![sums],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Add",
        vec![Some(input), Some(sums)],
        vec![result],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let samples = [(1_i64 << 32) - 1, 1, -3, 8, -3, -4, 0, 2];
    let mut input = device.allocate(64, true)?;
    let mut output = device.allocate(64, true)?;
    for (bytes, value) in input.host_bytes()?.chunks_exact_mut(8).zip(samples) {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[input.span(0..64)?],
        outputs: &[output.span(0..64)?],
    }])?;
    for (row, actual) in samples
        .chunks_exact(4)
        .zip(output.host_bytes()?.chunks_exact(32))
    {
        let mut sum = 0;
        for (&value, actual) in row.iter().zip(actual.chunks_exact(8)) {
            sum += value;
            assert_eq!(i64::from_le_bytes(actual.try_into().unwrap()), sum + value);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_scatter_add_and_gather() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, static_shape};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = ir();
    let mut value = || graph.create_value(DataType::Int64, static_shape([1, 4]));
    let (data, positions, updates, state, result) = (value(), value(), value(), value(), value());
    for id in [data, positions, updates] {
        graph.add_input(id);
    }
    graph.add_output(state);
    graph.add_output(result);
    let mut scatter = Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(data), Some(positions), Some(updates)],
        vec![state],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(-1));
    scatter
        .attributes
        .insert("reduction".into(), Attribute::String(b"add".to_vec()));
    graph.insert_node(scatter);
    let mut gather = Node::new(
        NodeId(1),
        "GatherElements",
        vec![Some(state), Some(positions)],
        vec![result],
    );
    gather.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(gather);
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let data = [121_i64, (1 << 32) - 1, 2, -5];
    let updates = [1_i64, -7, 9, 3];
    let run = |positions: [i64; 4], state: &mut [i64; 4], result: &mut [i64; 4]| {
        let input = |data: &[i64; 4]| {
            TensorView::new(
                DevicePtr(data.as_ptr().cast()),
                DataType::Int64,
                &[1, 4],
                &[4, 1],
                DeviceId::cpu(),
            )
        };
        let output = |data: &mut [i64; 4]| {
            TensorMut::new(
                DevicePtrMut(data.as_mut_ptr().cast()),
                DataType::Int64,
                &[1, 4],
                &[4, 1],
                DeviceId::cpu(),
            )
        };
        kernel.execute(
            &[input(&data), input(&positions), input(&updates)],
            &mut [output(state), output(result)],
        )
    };
    let mut state = [0; 4];
    let mut result = [0; 4];
    assert!(run([1, -1, i64::MAX, 2], &mut state, &mut result).is_err());
    assert_eq!(state, [0; 4]);
    assert_eq!(result, [0; 4]);
    run([1, -1, 1, 2], &mut state, &mut result)?;
    assert_eq!(state, [121, (1 << 32) + 9, 5, -12]);
    assert_eq!(result, [(1 << 32) + 9, -12, (1 << 32) + 9, 5]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_scatter_compact_status() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId};

    let device = metal_device()?;
    for index_channels in [1, 4] {
        let mut builder = device.builder()?;
        let data = Tensor::new([1, 2, 3, 4], Scalar::F32)?;
        let indices = Tensor::new([1, 1, 1, 4 * index_channels as i32], Scalar::I32)?;
        let updates = Tensor::new([1, 2, 1, 4], Scalar::F32)?;
        let inputs = [
            builder.input(data)?,
            builder.input(indices)?,
            builder.input(updates)?,
        ];
        let mut scatter = Node::new(NodeId(0), "ScatterElements", Vec::new(), Vec::new());
        scatter.attributes.insert("axis".into(), Attribute::Int(2));
        let shapes = [
            vec![1, 2, 3, 4],
            vec![1, 2, 1, index_channels],
            vec![1, 2, 1, 4],
        ];
        let (output, status) = crate::scatter::emit_checked(
            &mut builder,
            &scatter,
            18,
            &inputs,
            &shapes,
            DataType::Float32,
            data,
            true,
            false,
        )?;
        let (shared_check_output, shared_check_status) = crate::scatter::emit_checked(
            &mut builder,
            &scatter,
            18,
            &inputs,
            &shapes,
            DataType::Float32,
            data,
            false,
            false,
        )?;
        assert!(shared_check_status.is_none());
        let executable = builder.compile(&[
            output,
            status.expect("checked Scatter reports status"),
            shared_check_output,
        ])?;
        let mut values = vec![
            vec![0.0; 24],
            vec![0.0; 4 * index_channels],
            vec![7.0; 8],
            vec![0.0; 24],
            vec![0.0; 1],
            vec![0.0; 24],
        ];
        for (index, pair) in values[1].chunks_exact_mut(2).enumerate() {
            let bits = if index < index_channels { 1 } else { u32::MAX };
            pair[0] = f32::from_bits(bits);
            pair[1] = f32::from_bits(if index < index_channels { 0 } else { u32::MAX });
        }
        let high_word = values[1].len() - 1;
        values[1][high_word] = f32::from_bits(1);
        host_run(&executable, &mut values, &[0, 1, 2], &[3, 4, 5])?;
        assert_eq!(values[4], [1.0]);
        assert_eq!(values[3], values[5]);
        values[1][high_word] = f32::from_bits(u32::MAX);
        host_run(&executable, &mut values, &[0, 1, 2], &[3, 4, 5])?;
        let mut expected = [0.0; 24];
        expected[4..8].fill(7.0);
        expected[20..24].fill(7.0);
        assert_eq!(values[3], expected);
        assert_eq!(values[5], expected);
        assert_eq!(values[4], [0.0]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_float_equal_where() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let scores = graph.create_value(DataType::Float32, static_shape([4]));
    let masked_value = graph.create_value(DataType::Float32, static_shape([]));
    let fallback = graph.create_value(DataType::Float32, static_shape([]));
    let mask = graph.create_value(DataType::Bool, static_shape([4]));
    let output = graph.create_value(DataType::Float32, static_shape([4]));
    for id in [scores, masked_value, fallback] {
        graph.add_input(id);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Equal",
        vec![Some(scores), Some(masked_value)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Where",
        vec![Some(mask), Some(fallback), Some(scores)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        vec![-0., f32::NAN, 1., 0.],
        vec![0.],
        vec![-8.],
        vec![0.; 4],
    ];
    host_run(&executable, &mut values, &[0, 1, 2], &[3])?;
    assert_eq!(values[3][0], -8.);
    assert!(values[3][1].is_nan());
    assert_eq!(&values[3][2..], [1., -8.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_rank_lookup() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, RUNTIME_DOMAIN, static_shape};
    use nxrt_optimizer::rank_histogram::OP;

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(RUNTIME_DOMAIN, 1);
    let counts = graph.create_value(DataType::Int64, static_shape([2, 5]));
    let ranks = graph.create_value(DataType::Int64, static_shape([2, 5]));
    let output = graph.create_value(DataType::Int64, static_shape([2, 5]));
    graph.add_input(counts);
    graph.add_input(ranks);
    graph.add_output(output);
    let mut node = Node::new(NodeId(0), OP, vec![Some(counts), Some(ranks)], vec![output]);
    node.set_domain(RUNTIME_DOMAIN);
    node.version = Some(1);
    graph.insert_node(node);
    let executable = crate::drift::graph::compile(&device, &graph)?;

    let counts = [-2_i64, -1, -1, 4, 1 << 35, 9, 3, 7, 3, 0];
    let ranks = [i64::MIN, -1, 0, 5, i64::MAX, i64::MIN, 3, 6, 7, i64::MAX];
    let mut count_buffer = device.allocate(80, true)?;
    let mut rank_buffer = device.allocate(80, true)?;
    let mut result = device.allocate(80, true)?;
    for (buffer, values) in [(&mut count_buffer, counts), (&mut rank_buffer, ranks)] {
        for (bytes, value) in buffer.host_bytes()?.chunks_exact_mut(8).zip(values) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
    }
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[count_buffer.span(0..80)?, rank_buffer.span(0..80)?],
        outputs: &[result.span(0..80)?],
    }])?;
    for (i, (rank, bytes)) in ranks
        .into_iter()
        .zip(result.host_bytes()?.chunks_exact(8))
        .enumerate()
    {
        let row = i / 5;
        let expected = counts[row * 5..(row + 1) * 5]
            .iter()
            .filter(|&&count| count <= rank)
            .count();
        assert_eq!(
            i64::from_le_bytes(bytes.try_into().unwrap()),
            expected as i64
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_boolean_attention() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};
    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let q = value(&mut graph, 0, [1, 1, 2, 4]);
    let k = value(&mut graph, 1, [1, 1, 2, 4]);
    let v = value(&mut graph, 2, [1, 1, 2, 4]);
    let visibility = value(&mut graph, 3, [1, 1, 2, 2]);
    let zero = graph.create_value(DataType::Float32, static_shape([]));
    let mask = graph.create_value(DataType::Bool, static_shape([1, 1, 2, 2]));
    let output = value(&mut graph, 5, [1, 1, 2, 4]);
    for id in [q, k, v, visibility, zero] {
        graph.add_input(id);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(visibility), Some(zero)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        vec![1.; 8],
        vec![0.; 8],
        vec![2., 3., 5., 7., 11., 13., 17., 19.],
        vec![0., 1., 0., 0.],
        vec![0.],
        vec![0.; 8],
    ];
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5])?;
    assert_eq!(values[5], [11., 13., 17., 19., 0., 0., 0., 0.]);
    values[1][0] = f32::NAN;
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &[5])?;
    assert_eq!(values[5], [11., 13., 17., 19., 0., 0., 0., 0.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_single_query_attention_reuses_reads_without_touching_masked_keys() -> anyhow::Result<()>
{
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let q = value(&mut graph, 0, [1, 1, 1, 4]);
    let k = value(&mut graph, 1, [1, 1, 8, 4]);
    let v = value(&mut graph, 2, [1, 1, 8, 4]);
    let visibility = value(&mut graph, 3, [1, 1, 1, 8]);
    let zero = graph.create_value(DataType::Float32, static_shape([]));
    let mask = graph.create_value(DataType::Bool, static_shape([1, 1, 1, 8]));
    let output = value(&mut graph, 5, [1, 1, 1, 4]);
    for id in [q, k, v, visibility, zero] {
        graph.add_input(id);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(visibility), Some(zero)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut buffers = vec![
        vec![1., 0., 0., 0.],
        vec![f32::NAN; 32],
        vec![0.; 32],
        vec![0.; 8],
        vec![0.],
        vec![0.; 4],
    ];
    buffers[1][4..8].copy_from_slice(&[1., 0., 0., 0.]);
    buffers[1][24..28].copy_from_slice(&[-1., 0., 0., 0.]);
    buffers[2][4..8].fill(2.);
    buffers[2][24..28].fill(6.);
    buffers[3][1] = 1.;
    buffers[3][6] = 1.;
    host_run(&executable, &mut buffers, &[0, 1, 2, 3, 4], &[5])?;
    let expected = (2.0 * 1.0_f32.exp() + 6.0) / (1.0_f32.exp() + 1.0);
    assert!(buffers[5].iter().all(|x| (x - expected).abs() < 2e-6));
    buffers[3][6] = 0.;
    host_run(&executable, &mut buffers, &[0, 1, 2, 3, 4], &[5])?;
    assert_eq!(buffers[5], [2.; 4]);
    buffers[3][1] = 0.;
    host_run(&executable, &mut buffers, &[0, 1, 2, 3, 4], &[5])?;
    assert_eq!(buffers[5], [0.; 4]);
    buffers[3][1] = 1.;
    buffers[3][6] = 1.;
    buffers[1][4] = f32::INFINITY;
    buffers[1][24] = f32::INFINITY;
    host_run(&executable, &mut buffers, &[0, 1, 2, 3, 4], &[5])?;
    assert_eq!(buffers[5], [4.; 4]);
    buffers[1][4] = f32::NAN;
    host_run(&executable, &mut buffers, &[0, 1, 2, 3, 4], &[5])?;
    assert!(buffers[5].iter().all(|x| x.is_nan()));
    Ok(())
}

fn selection_broadcast_graph() -> nxrt_ir::Graph {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let mut graph = ir();
    let left = graph.create_value(DataType::Float32, static_shape([2, 1, 3, 1]));
    let right = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 5]));
    let mask = graph.create_value(DataType::Bool, static_shape([2, 2, 3, 5]));
    let output = graph.create_value(DataType::Float32, static_shape([2, 2, 3, 5]));
    graph.add_input(left);
    graph.add_input(right);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "LessOrEqual",
        vec![Some(left), Some(right)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Where",
        vec![Some(mask), Some(left), Some(right)],
        vec![output],
    ));
    graph
}

#[test]
fn selection_broadcast_needs_no_tile() -> anyhow::Result<()> {
    let ports = super::super::record_shader_ports(|api| {
        let device = Device::open_device(api, 0)?;
        crate::drift::graph::compile(&device, &selection_broadcast_graph())?;
        Ok(())
    })?;
    assert_eq!(ports, [(2, 1), (3, 1)]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_selection_broadcasts_singletons_across_all_axes() -> anyhow::Result<()> {
    let device = metal_device()?;
    let graph = selection_broadcast_graph();
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        vec![f32::NAN, -2., 3., 6., 0., f32::INFINITY],
        (0..10).map(|i| i as f32 - 3.).collect(),
        vec![f32::NAN; 60],
    ];
    host_run(&executable, &mut values, &[0, 1], &[2])?;
    for (i, &actual) in values[2].iter().enumerate() {
        let a = values[0][i / 30 * 3 + i / 5 % 3];
        let b = values[1][i / 15 % 2 * 5 + i % 5];
        assert_eq!(actual, if a <= b { a } else { b }, "output {i}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_selection_standalone_where_broadcasts_word_mask() -> anyhow::Result<()> {
    use crate::select_shader::{Operation, compile};

    let device = metal_device()?;
    let api = crate::region::builder::Api::new(device.api().clone(), "metal")?;
    let executable = compile(
        &api,
        Operation::Predicate(crate::SelectOp::Where, true),
        &[[1, 1, 2, 1], [1, 1, 1, 5], [1; 4]],
        [1, 1, 2, 5],
    )?;
    let mask = [1_i32, 0];
    let yes = [i32::MAX, -1, 123, 0, i32::MIN];
    let no = [42_i32];
    let mut out = [0_i32; 10];
    let mut error = [0; 1024];
    // SAFETY: Each live array covers its declared dense word shape. The
    // synchronous call has exclusive access to the separate output buffer.
    let status = unsafe {
        executable.run(
            &[
                mask.as_ptr().cast(),
                yes.as_ptr().cast(),
                no.as_ptr().cast(),
            ],
            &[out.as_mut_ptr().cast()],
            &mut error,
        )
    };
    assert_eq!(status, 0);
    assert_eq!(out[..5], yes);
    assert_eq!(out[5..], [42; 5]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_selection_standalone_broadcasts_signed_pairs() -> anyhow::Result<()> {
    use crate::select_shader::{Operation, Words, compile};

    let device = metal_device()?;
    let api = crate::region::builder::Api::new(device.api().clone(), "metal")?;
    let executable = compile(
        &api,
        Operation::Words(Words {
            code: 26,
            width: 8,
            signed: true,
        }),
        &[[1, 1, 2, 2], [1, 1, 1, 6]],
        [1, 1, 2, 6],
    )?;
    let left = [i64::MIN, (1_i64 << 45) + 1];
    let right = [1_i64, -7, (1_i64 << 39) + 5];
    let mut out = [0_i64; 6];
    let mut error = [0; 1024];
    // SAFETY: Dense little-endian pairs cover the declared word shapes.
    // The synchronous call writes only to the separate output array.
    let status = unsafe {
        executable.run(
            &[left.as_ptr().cast(), right.as_ptr().cast()],
            &[out.as_mut_ptr().cast()],
            &mut error,
        )
    };
    assert_eq!(status, 0);
    for (row, value) in left.into_iter().enumerate() {
        assert_eq!(
            out[row * 3..row * 3 + 3],
            right.map(|x| value.wrapping_sub(x))
        );
    }
    Ok(())
}
