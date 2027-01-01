use super::*;

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_decoder_cache_feeds_next_whole_graph_dispatch() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let width = 16usize;
    let window = 4usize;
    let mut graph = ir();
    let query = graph.create_named_value("query", DataType::Float32, static_shape([1, width]));
    let token = [1, 1, 1, width as i32];
    let cache = [1, 1, window as i32, width as i32];
    let remaining = [1, 1, window as i32 - 1, width as i32];
    let past_key = value(&mut graph, 1, cache);
    let past_value = value(&mut graph, 2, cache);
    let key = value(&mut graph, 3, token);
    let val = value(&mut graph, 4, token);
    let output = value(&mut graph, 5, token);
    let present_key = value(&mut graph, 6, cache);
    let present_value = value(&mut graph, 7, cache);
    let reshaped_query = value(&mut graph, 8, token);
    let prefix_key = value(&mut graph, 9, remaining);
    let prefix_value = value(&mut graph, 10, remaining);
    let transposed = value(&mut graph, 11, [1, 1, width as i32, window as i32]);
    let scores = value(&mut graph, 12, [1, 1, 1, window as i32]);
    let prob = value(&mut graph, 13, [1, 1, 1, window as i32]);
    for id in [query, past_key, past_value, key, val] {
        graph.add_input(id);
    }
    for id in [output, present_key, present_value] {
        graph.add_output(id);
    }
    let parameter = |graph: &mut nxrt_ir::Graph, name, values: &[i64]| {
        let id = graph.create_named_value(name, DataType::Int64, static_shape([values.len()]));
        let bytes = values.iter().flat_map(|p| p.to_le_bytes()).collect();
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![values.len()],
                bytes,
            ))),
        );
        id
    };
    let shape = parameter(&mut graph, "reshape_shape", &[1, 1, -1, width as i64]);
    let starts = parameter(&mut graph, "slice_starts", &[1]);
    let ends = parameter(&mut graph, "slice_ends", &[i64::MAX]);
    let axes = parameter(&mut graph, "slice_axes", &[-2]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(query), Some(shape)],
        vec![reshaped_query],
    ));
    for (index, (past, prefix, new, present)) in [
        (past_key, prefix_key, key, present_key),
        (past_value, prefix_value, val, present_value),
    ]
    .into_iter()
    .enumerate()
    {
        let slice = Node::new(
            NodeId(1 + index as u32 * 2),
            "Slice",
            vec![Some(past), Some(starts), Some(ends), Some(axes), None],
            vec![prefix],
        );
        graph.insert_node(slice);
        graph.insert_node(Op::ConcatRows.node(2 + index * 2, vec![prefix, new], present));
    }
    graph.insert_node(Op::TransposeMatrix.node(5, vec![present_key], transposed));
    graph.insert_node(Op::MatMul.node(6, vec![reshaped_query, transposed], scores));
    graph.insert_node(Op::Softmax.node(7, vec![scores], prob));
    graph.insert_node(Op::MatMul.node(8, vec![prob, present_value], output));
    assert!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Slice")
            .all(|n| !n.attributes.contains_key("axis"))
    );
    let executable = crate::drift::graph::compile(&device, &graph)?;

    let make = |seed: usize, len: usize| {
        (0..len)
            .map(|i| ((seed + i * 17) % 61) as f32 / 64.)
            .collect::<Vec<_>>()
    };
    let initial_k = make(7, width * window);
    let initial_v = make(13, width * window);
    let past_k = shared(&device, &initial_k)?;
    let past_v = shared(&device, &initial_v)?;
    let mut states = (0..2)
        .map(|_| {
            [width, width * window, width * window]
                .map(|n| device.allocate(n * 4, true))
                .into_iter()
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut reference = vec![
        vec![0.; width],
        initial_k,
        initial_v,
        vec![0.; width],
        vec![0.; width],
        vec![0.; width],
        vec![0.; width * window],
        vec![0.; width * window],
    ];
    let mut expected_states = Vec::new();
    for iteration in 0..2 {
        let q = make(2 + iteration, width);
        let k = make(21 + iteration, width);
        let v = make(41 + iteration, width);
        reference[0].copy_from_slice(&q);
        reference[3].copy_from_slice(&k);
        reference[4].copy_from_slice(&v);
        let (next_q, next_k, next_v) = (
            shared(&device, &q)?,
            shared(&device, &k)?,
            shared(&device, &v)?,
        );
        let (previous_k, previous_v) = if iteration == 0 {
            (&past_k, &past_v)
        } else {
            (&states[iteration - 1][1], &states[iteration - 1][2])
        };
        eprintln!("decoder-resident-cache step={iteration}");
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[
                next_q.span(0..width * 4)?,
                previous_k.span(0..width * window * 4)?,
                previous_v.span(0..width * window * 4)?,
                next_k.span(0..width * 4)?,
                next_v.span(0..width * 4)?,
            ],
            outputs: &[
                states[iteration][0].span(0..width * 4)?,
                states[iteration][1].span(0..width * window * 4)?,
                states[iteration][2].span(0..width * window * 4)?,
            ],
        }])?;
        eprintln!("decoder-host-reference step={iteration}");
        host_run(&executable, &mut reference, &[0, 1, 2, 3, 4], &[5, 6, 7])?;
        assert_eq!(
            &reference[6][..width * (window - 1)],
            &reference[1][width..]
        );
        assert_eq!(&reference[6][width * (window - 1)..], k);
        assert_eq!(
            &reference[7][..width * (window - 1)],
            &reference[2][width..]
        );
        assert_eq!(&reference[7][width * (window - 1)..], v);
        expected_states.push([5, 6, 7].map(|slot| super::super::f32_bytes(&reference[slot])));
        (reference[1], reference[6]) = (
            std::mem::take(&mut reference[6]),
            std::mem::take(&mut reference[1]),
        );
        (reference[2], reference[7]) = (
            std::mem::take(&mut reference[7]),
            std::mem::take(&mut reference[2]),
        );
    }
    // Check both steps only after the second dispatch has consumed the first
    // cache directly from the device-owned buffer allocations.
    for (step, (actual, expected)) in states.iter_mut().zip(expected_states).enumerate() {
        for (buffer, bytes) in actual.iter_mut().zip(expected) {
            assert_eq!(buffer.host_bytes()?, bytes.as_slice(), "decode step {step}");
        }
    }
    println!("decoder-resident-cache result steps=2 output_and_kv=exact");
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_onnx_attention() -> anyhow::Result<()> {
    check_whole_graph_onnx_attention(3, None)?;
    check_whole_graph_onnx_attention(0, None)?;
    check_whole_graph_onnx_attention(3, Some(1))?;
    check_whole_graph_onnx_attention(0, Some(0))
}

fn check_whole_graph_onnx_attention(past: i32, left: Option<usize>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, Node, NodeId};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), if left.is_some() { 29 } else { 24 });
    let (batch, heads, kv_heads, queries, depth, vd) = (2, 4, 2, 2, 8, 4);
    let total = past + queries;
    let shapes: [Shape; 10] = [
        [batch, heads, queries, depth],
        [batch, kv_heads, queries, depth],
        [batch, kv_heads, queries, vd],
        [1, 1, queries, total],
        [batch, kv_heads, past, depth],
        [batch, kv_heads, past, vd],
        [batch, heads, queries, vd],
        [batch, kv_heads, total, depth],
        [batch, kv_heads, total, vd],
        [batch, heads, queries, vd],
    ];
    let ids = shapes
        .iter()
        .enumerate()
        .map(|(i, &shape)| value(&mut graph, i, shape))
        .collect::<Vec<_>>();
    let masked = left != Some(1);
    let slots: Vec<_> = (0..6).filter(|&i| masked || i != 3).collect();
    for &i in &slots {
        graph.add_input(ids[i]);
    }
    for slot in [9, 7, 8] {
        graph.add_output(ids[slot]);
    }
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        ids[..6]
            .iter()
            .enumerate()
            .map(|(i, &id)| (masked || i != 3).then_some(id))
            .collect(),
        ids[6..9].to_vec(),
    );
    node.attributes
        .insert("is_causal".into(), Attribute::Int(1));
    if let Some(left) = left {
        node.attributes
            .insert("left_window_size".into(), Attribute::Int(left as i64));
        node.attributes
            .insert("softmax_precision".into(), Attribute::Int(1));
    }
    graph.insert_node(node);
    graph.insert_node(Node::new(
        NodeId(1),
        "Neg",
        vec![Some(ids[6])],
        vec![ids[9]],
    ));
    // Include a consumer after Attention so Y and both cache tensors share a graph.
    let mut values: Vec<Vec<f32>> = shapes
        .iter()
        .enumerate()
        .map(|(slot, shape)| {
            let len = shape.iter().product::<i32>() as usize;
            (0..len)
                .map(|i| (((slot * 19 + i * 11) % 73) as f32 - 36.) / 64.)
                .collect()
        })
        .collect();
    values[3].fill(0.);
    if masked {
        values[3][1] = -0.75;
    }
    if left.is_none() {
        values[3][total as usize..].fill(f32::NEG_INFINITY);
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    eprintln!("decoder-block-probe mode=onnx-grouped-attention sample=1");
    let inputs: Vec<_> = slots.into_iter().filter(|&i| past != 0 || i < 4).collect();
    host_run(&executable, &mut values, &inputs, &[9, 7, 8])?;

    let (batch, heads, kv_heads, queries, past, depth, vd, total) = (
        batch as usize,
        heads as usize,
        kv_heads as usize,
        queries as usize,
        past as usize,
        depth as usize,
        vd as usize,
        total as usize,
    );
    for b in 0..batch {
        for h in 0..kv_heads {
            let group = b * kv_heads + h;
            for (current, prior, updated, width) in [(1, 4, 7, depth), (2, 5, 8, vd)] {
                let base = group * total * width;
                assert_eq!(
                    &values[updated][base..base + past * width],
                    &values[prior][group * past * width..(group + 1) * past * width]
                );
                assert_eq!(
                    &values[updated][base + past * width..base + total * width],
                    &values[current][group * queries * width..(group + 1) * queries * width]
                );
            }
        }
        for h in 0..heads {
            let group = b * kv_heads + h / (heads / kv_heads);
            let query_head = b * heads + h;
            for q in 0..queries {
                let query = &values[0]
                    [(query_head * queries + q) * depth..(query_head * queries + q + 1) * depth];
                let logits: Vec<_> = (0..total)
                    .map(|k| {
                        if k > past + q || left.is_some_and(|l| k + l < past + q) {
                            return f32::NEG_INFINITY;
                        }
                        let key = &values[7]
                            [(group * total + k) * depth..(group * total + k + 1) * depth];
                        query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>()
                            / (depth as f32).sqrt()
                            + values[3][q * total + k]
                    })
                    .collect();
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp: Vec<_> = logits
                    .iter()
                    .map(|&score| {
                        if max.is_finite() {
                            (score - max).exp()
                        } else {
                            0.
                        }
                    })
                    .collect();
                let sum = exp.iter().sum::<f32>();
                for channel in 0..vd {
                    let want = if sum > 0. {
                        -exp.iter()
                            .enumerate()
                            .map(|(k, weight)| {
                                weight * values[8][(group * total + k) * vd + channel]
                            })
                            .sum::<f32>()
                            / sum
                    } else {
                        0.
                    };
                    let actual = values[9][(query_head * queries + q) * vd + channel];
                    assert!(
                        (actual - want).abs() <= 1e-5,
                        "batch {b}, head {h}, query {q}, channel {channel}: {actual} vs {want}"
                    );
                }
            }
        }
    }
    println!("whole-graph ONNX Attention matches masked GQA reference and exact K/V update");
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_rms_before_projection() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, Node, NodeId};
    let device = metal_device()?;
    for (axis, channels) in [(-1, 4), (-2, 4), (-1, 67), (-1, 260)] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 23);
        let shapes = [
            [1, 1, 2, channels],
            [1, 1, 1, channels],
            [1, 1, channels, 2],
            [1, 1, 2, channels],
            [1, 1, 2, 2],
        ];
        let ids: Vec<_> = shapes
            .into_iter()
            .enumerate()
            .map(|(i, shape)| value(&mut graph, i, shape))
            .collect();
        for &id in &ids[..3] {
            graph.add_input(id);
        }
        graph.add_output(ids[4]);
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(ids[0]), Some(ids[1])],
            vec![ids[3]],
        );
        rms.attributes.insert("axis".into(), Attribute::Int(axis));
        rms.attributes
            .insert("epsilon".into(), Attribute::Float(0.25));
        graph.insert_node(rms);
        let shape = graph.create_value(nxrt_ir::DataType::Int64, nxrt_ir::static_shape([4]));
        let reshaped = value(&mut graph, 5, [1, 1, 2, channels]);
        graph.insert_node(Node::new(
            NodeId(1),
            "Shape",
            vec![Some(ids[0])],
            vec![shape],
        ));
        graph.insert_node(Node::new(
            NodeId(2),
            "Reshape",
            vec![Some(ids[3]), Some(shape)],
            vec![reshaped],
        ));
        graph.insert_node(Op::MatMul.node(3, vec![reshaped, ids[2]], ids[4]));
        let exe = crate::drift::graph::compile(&device, &graph)?;
        let channels = channels as usize;
        let mut values = vec![
            (0..2 * channels)
                .map(|i| ((i * 13) % 19) as f32 / 4. - 2.0)
                .collect(),
            (0..channels)
                .map(|i| ((i * 7) % 11) as f32 / 8. - 0.25)
                .collect(),
            (0..2 * channels)
                .map(|i| ((i * 3) % 17) as f32 / 32. - 0.25)
                .collect(),
            vec![0.; 2 * channels],
            vec![0.; 4],
        ];
        host_run(&exe, &mut values, &[0, 1, 2], &[4])?;
        for row in 0..2 {
            let group = if axis == -1 {
                &values[0][row * channels..(row + 1) * channels]
            } else {
                &values[0][..]
            };
            let rms = (group.iter().map(|x| x * x).sum::<f32>() / group.len() as f32 + 0.25).sqrt();
            for col in 0..2 {
                let want = (0..channels)
                    .map(|i| {
                        values[0][row * channels + i] / rms * values[1][i] * values[2][i * 2 + col]
                    })
                    .sum::<f32>();
                assert!(
                    (values[4][row * 2 + col] - want).abs() < 1e-5,
                    "RMS axis {axis}, row {row}, col {col}"
                );
            }
        }
    }
    println!("RMSNormalization and projection share an executable and agree with the reference");
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_swish_reduce_and_flatten() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let x = value(&mut graph, 0, [1, 1, 2, 4]);
    let gate = value(&mut graph, 1, [1, 1, 2, 4]);
    let axes = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_initializer(
        axes,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            (-2_i64).to_le_bytes().to_vec(),
        ))),
    );
    let mean = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
    let y = graph.create_value(DataType::Float32, static_shape([1, 4]));
    graph.add_input(x);
    graph.add_output(y);
    let mut swish = Node::new(NodeId(0), "Swish", vec![Some(x)], vec![gate]);
    swish
        .attributes
        .insert("alpha".into(), Attribute::Float(0.5));
    graph.insert_node(swish);
    let mut reduce = Node::new(
        NodeId(1),
        "ReduceMean",
        vec![Some(gate), Some(axes)],
        vec![mean],
    );
    reduce
        .attributes
        .insert("keepdims".into(), Attribute::Int(0));
    graph.insert_node(reduce);
    let mut flatten = Node::new(NodeId(2), "Flatten", vec![Some(mean)], vec![y]);
    flatten.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(flatten);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![-2., 1., 3., -4., 7., -1., 3., 0.5], vec![0.; 4]];
    host_run(&executable, &mut values, &[0], &[1])?;
    let swish = |x: f32| x / (1. + (-0.5 * x).exp());
    for (col, &actual) in values[1].iter().enumerate() {
        let expected = (swish(values[0][col]) + swish(values[0][4 + col])) * 0.5;
        assert!(
            (actual - expected).abs() < 1e-5,
            "column {col}: {actual} vs {expected}"
        );
    }
    Ok(())
}

pub(super) fn load_gguf_projection_norm(
    index: &nxrt_loader::GgufGroupIndex<'_>,
    files: &mut [std::fs::File],
    name: &str,
    depth: usize,
) -> anyhow::Result<(usize, f32, Vec<f32>)> {
    use nxrt_loader::GgufMetadataValue::{Float32, Float64, String, Uint32};
    use std::io::{Read, Seek, SeekFrom};

    let meta = &index.index.metadata;
    let Some(String(arch)) = meta.get("general.architecture") else {
        anyhow::bail!("GGUF has no general.architecture");
    };
    let Some(Uint32(width)) = meta.get(format!("{arch}.embedding_length").as_str()) else {
        anyhow::bail!("GGUF has no unsigned {arch}.embedding_length");
    };
    let width = *width as usize;
    anyhow::ensure!(
        width > 0 && depth.is_multiple_of(width),
        "invalid grouped RMS width {width} for {depth} channels"
    );
    let epsilon = match meta.get(format!("{arch}.attention.layer_norm_rms_epsilon").as_str()) {
        Some(Float32(epsilon)) => *epsilon,
        Some(Float64(epsilon)) => *epsilon as f32,
        _ => anyhow::bail!("GGUF has no {arch}.attention.layer_norm_rms_epsilon"),
    };
    let storage = &index
        .index
        .tensors
        .get(name)
        .ok_or_else(|| anyhow::anyhow!("GGUF has no RMS scale {name}"))?
        .storage;
    anyhow::ensure!(
        storage.dtype == nxrt_ir::DataType::Float32 && storage.shape == [depth],
        "GGUF RMS scale {name} must have {depth} FP32 entries"
    );
    let file = &mut files[index.tensor_sources[name]];
    let mut bytes = vec![0; storage.bytes];
    file.seek(SeekFrom::Start(storage.offset as u64))?;
    file.read_exact(&mut bytes)?;
    let scale = bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    Ok((width, epsilon, scale))
}
