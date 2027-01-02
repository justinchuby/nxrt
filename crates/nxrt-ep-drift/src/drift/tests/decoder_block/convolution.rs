use super::*;

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_packed_rhs_prefill_lightning_indexer_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::DataType::{Float8E4M3FN, Float16, Float32};
    for (queries, keys, dtype) in [
        (24, 32, Float16),
        (1, 35, Float32),
        (3, 35, Float32),
        (16, 36, Float32),
        (1, 144, Float8E4M3FN),
        (1, 132, Float32),
        (3, 1056, Float32),
        (4, 1028, Float32),
    ] {
        check_masked_scores(queries, keys, dtype)?;
    }
    Ok(())
}

fn check_masked_scores(
    queries: usize,
    keys: usize,
    dtype: nxrt_ir::DataType,
) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let (heads, depth) = (4usize, 128usize);
    let packed = dtype != DataType::Float32;
    let scale = (depth as f32).sqrt();

    let mut graph = ir();
    let q_id = graph.create_value(DataType::Float32, static_shape([1, queries, heads, depth]));
    let pool_id = graph.create_value(dtype, static_shape([1, keys, depth]));
    let mask_i64 = graph.create_value(DataType::Int64, static_shape([1, queries, keys]));
    let zero_i64 = graph.create_value(DataType::Int64, static_shape([]));
    let mask_id = graph.create_value(DataType::Bool, static_shape([1, queries, keys]));
    let widened = if packed {
        graph.create_value(DataType::Float32, static_shape([1, keys, depth]))
    } else {
        pool_id
    };
    let transposed = graph.create_value(DataType::Float32, static_shape([1, depth, keys]));
    let rhs = graph.create_value(DataType::Float32, static_shape([1, 1, depth, keys]));
    let dots = graph.create_value(DataType::Float32, static_shape([1, queries, heads, keys]));
    let relu = graph.create_value(DataType::Float32, static_shape([1, queries, heads, keys]));
    let sum = graph.create_value(DataType::Float32, static_shape([1, queries, keys]));
    let scaled = graph.create_value(DataType::Float32, static_shape([1, queries, keys]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, queries, keys]));

    let axes1 = graph.create_value(DataType::Int64, static_shape([1]));
    let axes2 = graph.create_value(DataType::Int64, static_shape([1]));
    let scale_id = graph.create_value(DataType::Float32, static_shape([]));
    let ninf_id = graph.create_value(DataType::Float32, static_shape([]));
    graph.set_initializer(
        zero_i64,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.set_initializer(
        axes1,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 1i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.set_initializer(
        axes2,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 2i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.set_initializer(
        scale_id,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![], scale.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.set_initializer(
        ninf_id,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![],
                f32::NEG_INFINITY.to_le_bytes().to_vec(),
            )
            .into(),
        ),
    );
    graph.add_input(q_id);
    graph.add_input(pool_id);
    graph.add_input(mask_i64);
    graph.add_output(out_id);

    graph.insert_node(Node::new(
        NodeId(8),
        "Greater",
        vec![Some(mask_i64), Some(zero_i64)],
        vec![mask_id],
    ));
    if packed {
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(pool_id)], vec![widened]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
    }
    let mut tr = Node::new(
        NodeId(1),
        "Transpose",
        vec![Some(widened)],
        vec![transposed],
    );
    tr.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(tr);
    graph.insert_node(Node::new(
        NodeId(2),
        "Unsqueeze",
        vec![Some(transposed), Some(axes1)],
        vec![rhs],
    ));
    graph.insert_node(Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(q_id), Some(rhs)],
        vec![dots],
    ));
    graph.insert_node(Node::new(NodeId(4), "Relu", vec![Some(dots)], vec![relu]));
    let mut rsum = Node::new(
        NodeId(5),
        "ReduceSum",
        vec![Some(relu), Some(axes2)],
        vec![sum],
    );
    rsum.attributes.insert("keepdims".into(), Attribute::Int(0));
    graph.insert_node(rsum);
    graph.insert_node(Node::new(
        NodeId(6),
        "Div",
        vec![Some(sum), Some(scale_id)],
        vec![scaled],
    ));
    graph.insert_node(Node::new(
        NodeId(7),
        "Where",
        vec![Some(mask_id), Some(scaled), Some(ninf_id)],
        vec![out_id],
    ));

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;

    let vq: Vec<f32> = (0..queries * heads * depth)
        .map(|i| (((i * 19 + 7) % 29) as f32 - 14.0) * 0.08)
        .collect();
    let mut vk: Vec<f32> = (0..keys * depth)
        .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.07)
        .collect();
    let bank = if dtype == DataType::Float8E4M3FN {
        use nxrt_ep_api::float8_cast::{CastAttributes, Float8};
        let opts = CastAttributes::defaults(19).resolve("Cast", DataType::Float32, dtype)?;
        vk.iter_mut()
            .map(|v| {
                let code = Float8::E4M3FN.encode(f64::from(*v), opts);
                *v = Float8::E4M3FN.decode(code) as f32;
                code
            })
            .collect()
    } else if packed {
        vk.iter_mut()
            .flat_map(|v| {
                let h = half::f16::from_f32(*v);
                *v = h.to_f32();
                h.to_bits().to_ne_bytes()
            })
            .collect::<Vec<_>>()
    } else {
        vk.iter().flat_map(|v| v.to_ne_bytes()).collect()
    };
    let vmask: Vec<i64> = (0..queries * keys)
        .map(|idx| {
            let q = idx / keys;
            let k = idx % keys;
            i64::from(if keys >= 128 {
                q != 2 && (k == keys - 1 || (k < keys - 16 && (k + q) % 7 != 0))
            } else if packed {
                k < 20 && k <= q
            } else {
                k < 20 || k == keys - 1 - q
            })
        })
        .collect();

    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::DeviceId;
    let cpu = DeviceId::cpu();
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let graph = crate::drift::graph::replay::planned_with_inputs(
        graph,
        "PackedRhsScores",
        &[
            &float_bytes(&vq),
            &bank,
            &vmask
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        ],
    )?;
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let mut actual = vec![0.0_f32; queries * keys];
    kernel.execute(
        &[
            TensorView::new(
                DevicePtr(vq.as_ptr().cast()),
                DataType::Float32,
                &[1, queries, heads, depth],
                &[
                    (queries * heads * depth) as i64,
                    (heads * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(bank.as_ptr().cast()),
                dtype,
                &[1, keys, depth],
                &[(keys * depth) as i64, depth as i64, 1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vmask.as_ptr().cast()),
                DataType::Int64,
                &[1, queries, keys],
                &[(queries * keys) as i64, keys as i64, 1],
                cpu,
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, queries, keys],
            &[(queries * keys) as i64, keys as i64, 1],
            cpu,
        )],
    )?;

    for q in 0..queries {
        for k in 0..keys {
            let got = actual[q * keys + k];
            if vmask[q * keys + k] == 0 {
                assert!(
                    got == f32::NEG_INFINITY,
                    "masked ({q},{k}) expected -inf, got {got}"
                );
            } else {
                let mut total = 0.0_f32;
                for h in 0..heads {
                    let mut dot = 0.0_f32;
                    for d in 0..depth {
                        let qv = vq[((q * heads) + h) * depth + d];
                        let kv = vk[k * depth + d];
                        dot += qv * kv;
                    }
                    total += dot.max(0.0);
                }
                let expected = total / scale;
                assert!(
                    (got - expected).abs() < 1e-4,
                    "lightning indexer mismatch at ({q},{k}): got={got} expected={expected}"
                );
            }
        }
    }
    let _ = device;
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_causal_conv_token_major_prefill_matches_reference() -> anyhow::Result<()> {
    let device = metal_device()?;
    check_token_outputs(&device, 12, &[], true)?;
    let parts = [(20, 32), (0, 4), (4, 20)];
    check_token_outputs(&device, 4, &parts, false)?;
    check_token_outputs(&device, 5, &parts, false)?;
    check_token_outputs(&device, 4, &parts, true)?;
    check_token_outputs(&device, 4, &[(0, 6), (6, 20), (20, 32)], false)?;
    check_token_outputs(&device, 4, &[(0, 4), (4, 24), (20, 32)], false)
}

#[test]
#[cfg(target_os = "macos")]
fn token_major_conv_emits_one_shader_for_aligned_parts() -> anyhow::Result<()> {
    let g = token_output_graph(4, 32, &[(20, 32), (0, 4), (4, 20)], false);
    super::super::assert_single_shader(&g)
}

fn token_output_graph(
    seq: usize,
    channels: usize,
    parts: &[(usize, usize)],
    expose: bool,
) -> nxrt_ir::Graph {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    let (taps, history) = (4usize, 3usize);

    let mut graph = ir();
    graph.set_opset_import("com.microsoft", 1);
    let src_id = graph.create_value(DataType::Float32, static_shape([1, seq, channels]));
    let w_id = graph.create_value(DataType::Float32, static_shape([channels, 1, taps]));
    let past_id = graph.create_value(DataType::Float32, static_shape([1, channels, history]));
    let x_t = graph.create_value(DataType::Float32, static_shape([1, channels, seq]));
    let y_t = graph.create_value(DataType::Float32, static_shape([1, channels, seq]));
    let present_id = graph.create_value(DataType::Float32, static_shape([1, channels, history]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, seq, channels]));
    graph.add_input(src_id);
    graph.add_input(w_id);
    graph.add_input(past_id);
    let mut t_in = Node::new(NodeId(0), "Transpose", vec![Some(src_id)], vec![x_t]);
    t_in.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(t_in);

    let mut conv = Node::new(
        NodeId(1),
        "CausalConvWithState",
        vec![Some(x_t), Some(w_id), None, Some(past_id)],
        vec![y_t, present_id],
    );
    conv.set_domain("com.microsoft");
    conv.version = Some(1);
    conv.attributes
        .insert("activation".into(), Attribute::String("silu".into()));
    conv.attributes.insert("ndim".into(), Attribute::Int(1));
    graph.insert_node(conv);

    let mut t_out = Node::new(NodeId(2), "Transpose", vec![Some(y_t)], vec![out_id]);
    t_out
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(t_out);

    if expose {
        graph.add_output(out_id);
    }
    for (i, &(start, end)) in parts.iter().enumerate() {
        let mut constant = |value: i64| {
            let id = graph.create_value(DataType::Int64, static_shape([1]));
            graph.set_initializer(
                id,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Int64, vec![1], value.to_le_bytes().to_vec())
                        .into(),
                ),
            );
            Some(id)
        };
        let inputs = vec![
            Some(out_id),
            constant(start as i64),
            constant(end as i64),
            constant(-1),
        ];
        let part = graph.create_value(DataType::Float32, static_shape([1, seq, end - start]));
        graph.insert_node(Node::new(
            NodeId((3 + i) as u32),
            "Slice",
            inputs,
            vec![part],
        ));
        graph.add_output(part);
    }
    graph.add_output(present_id);
    graph
}

fn check_token_outputs(
    device: &Device,
    seq: usize,
    parts: &[(usize, usize)],
    expose: bool,
) -> anyhow::Result<()> {
    let (channels, taps, history) = (32usize, 4usize, 3usize);
    let graph = token_output_graph(seq, channels, parts, expose);
    let ranges: Vec<_> = expose
        .then_some((0, channels))
        .into_iter()
        .chain(parts.iter().copied())
        .collect();
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let graph = {
        let g = crate::drift::graph::replay::planned(graph, "TokenMajorConv")?;
        let conv = g
            .nodes()
            .values()
            .find(|n| n.op_type == "TokenMajorConv")
            .unwrap();
        let partitioned = seq == 4 && !expose && parts == [(20, 32), (0, 4), (4, 20)];
        assert_eq!(conv.outputs().len(), if partitioned { 4 } else { 2 });
        g
    };
    let executable = crate::drift::graph::compile(device, &graph)?;
    let vsrc: Vec<f32> = (0..seq * channels)
        .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.1)
        .collect();
    let vw: Vec<f32> = (0..channels * taps)
        .map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.08)
        .collect();
    let vpast: Vec<f32> = (0..channels * history)
        .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.09)
        .collect();

    let mut exp_y = vec![0.0f32; seq * channels];
    let mut exp_pres = vec![0.0f32; channels * history];
    for c in 0..channels {
        for t in 0..seq {
            let mut acc = 0.0f32;
            for k in 0..taps {
                let pos = t as isize + k as isize - history as isize;
                let sample = if pos < 0 {
                    vpast[c * history + (pos + history as isize) as usize]
                } else {
                    vsrc[pos as usize * channels + c]
                };
                acc += sample * vw[c * taps + k];
            }
            exp_y[t * channels + c] = acc / (1.0 + (-acc).exp());
        }
        for h in 0..history {
            exp_pres[c * history + h] = vsrc[(seq - history + h) * channels + c];
        }
    }

    let bsrc = shared(device, &vsrc)?;
    let bw = shared(device, &vw)?;
    let bpast = shared(device, &vpast)?;
    let mut results = ranges
        .iter()
        .map(|&(start, end)| device.allocate(seq * (end - start) * 4, true))
        .collect::<Result<Vec<_>>>()?;
    let mut bpres = device.allocate(exp_pres.len() * 4, true)?;
    let mut outputs = results
        .iter_mut()
        .zip(&ranges)
        .map(|(buf, &(start, end))| buf.span(0..seq * (end - start) * 4))
        .collect::<Result<Vec<_>>>()?;
    outputs.push(bpres.span(0..exp_pres.len() * 4)?);
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            bsrc.span(0..vsrc.len() * 4)?,
            bw.span(0..vw.len() * 4)?,
            bpast.span(0..vpast.len() * 4)?,
        ],
        outputs: &outputs,
    }])?;
    drop(outputs);
    for (buffer, (start, end)) in results.iter_mut().zip(ranges) {
        let expected: Vec<_> = exp_y
            .chunks_exact(channels)
            .flat_map(|row| row[start..end].iter().copied())
            .collect();
        assert!(
            max_abs_difference(buffer.host_bytes()?, &expected) < 1e-5,
            "token-major CausalConv output mismatch for {start}..{end}"
        );
    }
    assert!(
        max_abs_difference(bpres.host_bytes()?, &exp_pres) < 1e-6,
        "token-major CausalConv present_state mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_causal_conv_token_major_valid_tokens_matches_unpadded_state() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let (bucket, valid_len, channels, taps, history) = (16usize, 7usize, 32usize, 4usize, 3usize);

    let mut graph = ir();
    graph.set_opset_import("com.microsoft", 1);
    let src_id = graph.create_value(DataType::Float32, static_shape([1, bucket, channels]));
    let w_id = graph.create_value(DataType::Float32, static_shape([channels, 1, taps]));
    let past_id = graph.create_value(DataType::Float32, static_shape([1, channels, history]));
    let vt_id = graph.create_value(DataType::Int64, static_shape([1]));
    graph.value_mut(vt_id).set_name(Some("valid_tokens".into()));
    let offs_id = graph.create_value(DataType::Int64, static_shape([history]));
    graph.set_initializer(
        offs_id,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![history],
                [0i64, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
            .into(),
        ),
    );
    let x_t = graph.create_value(DataType::Float32, static_shape([1, channels, bucket]));
    let y_t = graph.create_value(DataType::Float32, static_shape([1, channels, bucket]));
    let conv_pres_unused =
        graph.create_value(DataType::Float32, static_shape([1, channels, history]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, bucket, channels]));
    let combined_id = graph.create_value(
        DataType::Float32,
        static_shape([1, channels, history + bucket]),
    );
    let idx_id = graph.create_value(DataType::Int64, static_shape([history]));
    let present_id = graph.create_value(DataType::Float32, static_shape([1, channels, history]));
    graph.add_input(src_id);
    graph.add_input(w_id);
    graph.add_input(past_id);
    graph.add_input(vt_id);
    graph.add_output(out_id);
    graph.add_output(present_id);

    let mut t_in = Node::new(NodeId(0), "Transpose", vec![Some(src_id)], vec![x_t]);
    t_in.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(t_in);

    let mut conv = Node::new(
        NodeId(1),
        "CausalConvWithState",
        vec![Some(x_t), Some(w_id), None, Some(past_id)],
        vec![y_t, conv_pres_unused],
    );
    conv.set_domain("com.microsoft");
    conv.version = Some(1);
    conv.attributes
        .insert("activation".into(), Attribute::String("silu".into()));
    conv.attributes.insert("ndim".into(), Attribute::Int(1));
    graph.insert_node(conv);

    let mut t_out = Node::new(NodeId(2), "Transpose", vec![Some(y_t)], vec![out_id]);
    t_out
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    graph.insert_node(t_out);

    let mut concat = Node::new(
        NodeId(3),
        "Concat",
        vec![Some(past_id), Some(x_t)],
        vec![combined_id],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(concat);

    graph.insert_node(Node::new(
        NodeId(4),
        "Add",
        vec![Some(vt_id), Some(offs_id)],
        vec![idx_id],
    ));

    let mut gather = Node::new(
        NodeId(5),
        "Gather",
        vec![Some(combined_id), Some(idx_id)],
        vec![present_id],
    );
    gather.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(gather);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let vsrc: Vec<f32> = (0..bucket * channels)
        .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.1)
        .collect();
    let vw: Vec<f32> = (0..channels * taps)
        .map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.08)
        .collect();
    let vpast: Vec<f32> = (0..channels * history)
        .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.09)
        .collect();

    for vlen in [1usize, 2, valid_len, bucket] {
        let mut exp_pres = vec![0.0f32; channels * history];
        for c in 0..channels {
            for h in 0..history {
                let pos = vlen as isize - history as isize + h as isize;
                exp_pres[c * history + h] = if pos < 0 {
                    vpast[c * history + (pos + history as isize) as usize]
                } else {
                    vsrc[pos as usize * channels + c]
                };
            }
        }
        let bsrc = shared(&device, &vsrc)?;
        let bw = shared(&device, &vw)?;
        let bpast = shared(&device, &vpast)?;
        let vt_bytes = (vlen as i64).to_le_bytes();
        let mut bvt = device.allocate(8, true)?;
        bvt.host_bytes()?[..8].copy_from_slice(&vt_bytes);
        let by = device.allocate(bucket * channels * 4, true)?;
        let mut bpres = device.allocate(exp_pres.len() * 4, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[
                bsrc.span(0..vsrc.len() * 4)?,
                bw.span(0..vw.len() * 4)?,
                bpast.span(0..vpast.len() * 4)?,
                bvt.span(0..8)?,
            ],
            outputs: &[
                by.span(0..bucket * channels * 4)?,
                bpres.span(0..exp_pres.len() * 4)?,
            ],
        }])?;
        assert!(
            max_abs_difference(bpres.host_bytes()?, &exp_pres) < 1e-6,
            "valid_tokens={vlen} CausalConv present_state mismatch"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_flat_stream_rms_prefill_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let (tokens, streams, width) = (16usize, 4usize, 64usize);
    let total = streams * width;
    let eps = 1e-6_f32;

    let mut graph = ir();
    graph.set_opset_import("", 23);
    let x_id = graph.create_value(DataType::Float32, static_shape([1, tokens, total]));
    let scale_id = graph.create_value(DataType::Float32, static_shape([streams, width]));
    let exp_id = graph.create_value(DataType::Float32, static_shape([1, tokens, streams, width]));
    let norm_id = graph.create_value(DataType::Float32, static_shape([1, tokens, streams, width]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, tokens, total]));
    let sh_exp = graph.create_value(DataType::Int64, static_shape([4]));
    let sh_flat = graph.create_value(DataType::Int64, static_shape([3]));
    graph.set_initializer(
        sh_exp,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![4],
                [1i64, tokens as i64, streams as i64, width as i64]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            )
            .into(),
        ),
    );
    graph.set_initializer(
        sh_flat,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![3],
                [1i64, tokens as i64, total as i64]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            )
            .into(),
        ),
    );
    graph.add_input(x_id);
    graph.add_input(scale_id);
    graph.add_output(out_id);

    graph.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(x_id), Some(sh_exp)],
        vec![exp_id],
    ));
    let mut rms = Node::new(
        NodeId(1),
        "RMSNormalization",
        vec![Some(exp_id), Some(scale_id)],
        vec![norm_id],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    graph.insert_node(rms);
    graph.insert_node(Node::new(
        NodeId(2),
        "Reshape",
        vec![Some(norm_id), Some(sh_flat)],
        vec![out_id],
    ));

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let vx: Vec<f32> = (0..tokens * total)
        .map(|i| (((i * 23 + 11) % 29) as f32 - 14.0) * 0.1)
        .collect();
    let vs: Vec<f32> = (0..total)
        .map(|i| 0.5 + ((i * 7) % 13) as f32 * 0.05)
        .collect();
    let mut expected = vec![0.0f32; tokens * total];
    for t in 0..tokens {
        for st in 0..streams {
            let base = t * total + st * width;
            let mean_sq = vx[base..base + width].iter().map(|&v| v * v).sum::<f32>() / width as f32;
            let denom = (mean_sq + eps).sqrt();
            for j in 0..width {
                expected[base + j] = (vx[base + j] / denom) * vs[st * width + j];
            }
        }
    }
    let bx = shared(&device, &vx)?;
    let bs = shared(&device, &vs)?;
    let mut by = device.allocate(expected.len() * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[bx.span(0..vx.len() * 4)?, bs.span(0..vs.len() * 4)?],
        outputs: &[by.span(0..expected.len() * 4)?],
    }])?;
    assert!(
        max_abs_difference(by.host_bytes()?, &expected) < 1e-5,
        "multi-token FlatStreamRms mismatch"
    );
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    {
        let mut wire = crate::drift::graph::check_replay(
            graph,
            crate::fusion::Rules::DriftFlatStreamRms,
            "FlatStreamRMS",
            |exe| {
                let mut values = vec![vx.clone(), vs.clone(), vec![f32::NAN; expected.len()]];
                host_run(exe, &mut values, &[0, 1], &[2])?;
                assert!(
                    values[2]
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| (a - b).abs() < 1e-5)
                );
                Ok(())
            },
        )?;
        let id = wire.nodes().keys().next().unwrap();
        wire.node_mut(id)
            .attributes_mut()
            .insert("streams".into(), Attribute::Int(3));
        assert!(!crate::drift::graph::admits_source(&wire));
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_attention_prefill_m4_packed_f16_matches_reference() -> anyhow::Result<()> {
    for (queries, keys, depth) in [(20, 64, 64), (37, 96, 256), (257, 320, 512)] {
        check_packed_prefill(queries, keys, depth)?;
    }
    Ok(())
}

fn check_packed_prefill(queries: usize, keys: usize, depth: usize) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let (heads, kv_heads) = (4usize, 2usize);
    let scale = 1.0f32 / (depth as f32).sqrt();

    let mut graph = ir();
    graph.set_opset_import("", 23);
    let q_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
    let k_f16 = graph.create_value(DataType::Float16, static_shape([1, kv_heads, keys, depth]));
    let v_f16 = graph.create_value(DataType::Float16, static_shape([1, kv_heads, keys, depth]));
    let mask_i64 = graph.create_value(DataType::Int64, static_shape([1, 1, queries, keys]));
    let zero_i64 = graph.create_value(DataType::Int64, static_shape([]));
    let mask_bool = graph.create_value(DataType::Bool, static_shape([1, 1, queries, keys]));
    let k_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
    let v_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
    graph.set_initializer(
        zero_i64,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.add_input(q_id);
    graph.add_input(k_f16);
    graph.add_input(v_f16);
    graph.add_input(mask_i64);
    graph.add_output(out_id);

    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(mask_i64), Some(zero_i64)],
        vec![mask_bool],
    ));
    let mut ck = Node::new(NodeId(1), "Cast", vec![Some(k_f16)], vec![k_f32]);
    ck.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(ck);
    let mut cv = Node::new(NodeId(2), "Cast", vec![Some(v_f16)], vec![v_f32]);
    cv.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cv);
    let mut attn = Node::new(
        NodeId(3),
        "Attention",
        vec![Some(q_id), Some(k_f32), Some(v_f32), Some(mask_bool)],
        vec![out_id],
    );
    attn.attributes
        .insert("scale".into(), Attribute::Float(scale));
    graph.insert_node(attn);

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;

    let vq: Vec<f32> = (0..heads * queries * depth)
        .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.08)
        .collect();
    let vk: Vec<u16> = (0..kv_heads * keys * depth)
        .map(|i| half::f16::from_f32((((i * 13 + 7) % 19) as f32 - 9.0) * 0.07).to_bits())
        .collect();
    let vv: Vec<u16> = (0..kv_heads * keys * depth)
        .map(|i| half::f16::from_f32((((i * 17 + 3) % 21) as f32 - 10.0) * 0.06).to_bits())
        .collect();
    // Leave a full tile masked and cross a tile boundary in the wider cases.
    let vmask: Vec<i64> = (0..queries * keys)
        .map(|idx| i64::from((idx % keys) <= (idx / keys)))
        .collect();

    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::DeviceId;
    let cpu = DeviceId::cpu();
    let mut actual = vec![0.0_f32; heads * queries * depth];
    kernel.execute(
        &[
            TensorView::new(
                DevicePtr(vq.as_ptr().cast()),
                DataType::Float32,
                &[1, heads, queries, depth],
                &[
                    (heads * queries * depth) as i64,
                    (queries * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vk.as_ptr().cast()),
                DataType::Float16,
                &[1, kv_heads, keys, depth],
                &[
                    (kv_heads * keys * depth) as i64,
                    (keys * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vv.as_ptr().cast()),
                DataType::Float16,
                &[1, kv_heads, keys, depth],
                &[
                    (kv_heads * keys * depth) as i64,
                    (keys * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vmask.as_ptr().cast()),
                DataType::Int64,
                &[1, 1, queries, keys],
                &[
                    (queries * keys) as i64,
                    (queries * keys) as i64,
                    keys as i64,
                    1,
                ],
                cpu,
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, heads, queries, depth],
            &[
                (heads * queries * depth) as i64,
                (queries * depth) as i64,
                depth as i64,
                1,
            ],
            cpu,
        )],
    )?;

    let mut expected = vec![0.0f32; heads * queries * depth];
    for h in 0..heads {
        let kh = (h * kv_heads) / heads;
        for q in 0..queries {
            let mut scores = vec![f32::NEG_INFINITY; keys];
            let mut max_s = f32::NEG_INFINITY;
            for k in 0..keys {
                if vmask[q * keys + k] == 0 {
                    continue;
                }
                let mut dot = 0.0f32;
                for d in 0..depth {
                    let qv = vq[(h * queries + q) * depth + d];
                    let kv = half::f16::from_bits(vk[(kh * keys + k) * depth + d]).to_f32();
                    dot += qv * kv;
                }
                let s = dot * scale;
                scores[k] = s;
                max_s = max_s.max(s);
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                if s.is_finite() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                } else {
                    *s = 0.0;
                }
            }
            for d in 0..depth {
                let mut acc = 0.0f32;
                for (k, &w) in scores.iter().enumerate() {
                    if w > 0.0 {
                        let vv_f = half::f16::from_bits(vv[(kh * keys + k) * depth + d]).to_f32();
                        acc += (w / sum) * vv_f;
                    }
                }
                expected[(h * queries + q) * depth + d] = acc;
            }
        }
    }
    let tensor_ops = device.supports_tensor_ops()?;
    let tol = if tensor_ops { 2e-3 } else { 1e-4 };
    assert!(actual.iter().all(|v| v.is_finite()), "depth={depth}");
    let max_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < tol,
        "PackedF16 prefill Attention mismatch at depth={depth}: max_diff={max_diff} (tol={tol}, tensor_ops={tensor_ops})"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_fp8_e4m3fn_cast_and_attention_prefill_matches_reference() -> anyhow::Result<()> {
    use nxrt_ep_api::float8_cast::{CastAttributes, Float8};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Node, NodeId, TensorData, WeightRef, static_shape,
    };

    let device = metal_device()?;
    let opts =
        CastAttributes::defaults(19).resolve("Cast", DataType::Float32, DataType::Float8E4M3FN)?;

    // 1. Exhaustive bit-exact Float32 -> Float8E4M3FN -> Float32 round-trip across
    //    all 256 FP8 codes plus saturation, +/-Inf, ties-to-even, and NaN.
    let mut inputs_f32: Vec<f32> = (0u8..=255u8)
        .map(|code| Float8::E4M3FN.decode(code) as f32)
        .collect();
    inputs_f32.extend_from_slice(&[
        500.0,
        -500.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.0009765625, // exact 2^-10 halfway to smallest subnormal -> ties to 0
        0.0009766,    // slightly above 2^-10 -> rounds to 0x01
        464.0,        // saturates to 448.0 (0x7e)
    ]);
    while !inputs_f32.len().is_multiple_of(16) {
        inputs_f32.push(0.0);
    }
    let n = inputs_f32.len();
    let mut cast_graph = ir();
    cast_graph.set_opset_import("", 23);
    let x_id = cast_graph.create_value(DataType::Float32, static_shape([1, n]));
    let f8_id = cast_graph.create_value(DataType::Float8E4M3FN, static_shape([1, n]));
    let y_id = cast_graph.create_value(DataType::Float32, static_shape([1, n]));
    cast_graph.add_input(x_id);
    cast_graph.add_output(f8_id);
    cast_graph.add_output(y_id);
    let mut c_pack = Node::new(NodeId(0), "Cast", vec![Some(x_id)], vec![f8_id]);
    c_pack
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float8E4M3FN as i64));
    cast_graph.insert_node(c_pack);
    let mut c_unpack = Node::new(NodeId(1), "Cast", vec![Some(f8_id)], vec![y_id]);
    c_unpack
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    cast_graph.insert_node(c_unpack);

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let cast_kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &cast_graph)?;
    let cpu = DeviceId::cpu();
    let mut got_f8 = vec![0u8; n];
    let mut got_f32 = vec![0.0f32; n];
    cast_kernel.execute(
        &[TensorView::new(
            DevicePtr(inputs_f32.as_ptr().cast()),
            DataType::Float32,
            &[1, n],
            &[n as i64, 1],
            cpu,
        )],
        &mut [
            TensorMut::new(
                DevicePtrMut(got_f8.as_mut_ptr().cast()),
                DataType::Float8E4M3FN,
                &[1, n],
                &[n as i64, 1],
                cpu,
            ),
            TensorMut::new(
                DevicePtrMut(got_f32.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, n],
                &[n as i64, 1],
                cpu,
            ),
        ],
    )?;
    for (idx, &v) in inputs_f32.iter().enumerate() {
        let exp_code = Float8::E4M3FN.encode(v as f64, opts);
        let exp_f32 = Float8::E4M3FN.decode(exp_code) as f32;
        if exp_f32.is_nan() {
            assert_eq!(got_f8[idx] & 0x7f, 0x7f, "NaN code mismatch at {idx}");
            assert!(got_f32[idx].is_nan(), "NaN unpack mismatch at {idx}");
        } else {
            assert_eq!(
                got_f8[idx], exp_code,
                "FP8 pack mismatch at {idx} (input={v}): got=0x{:02x} exp=0x{:02x}",
                got_f8[idx], exp_code
            );
            assert_eq!(
                got_f32[idx].to_bits(),
                exp_f32.to_bits(),
                "FP8 unpack mismatch at {idx} (code=0x{exp_code:02x}): got={} exp={}",
                got_f32[idx],
                exp_f32
            );
        }
    }

    // 2. PackedF8E4M3 Metal 4 FlashAttention-2 prefill (queries=20, keys=64, depth=64).
    let (heads, kv_heads, queries, keys, depth) = (4usize, 2usize, 20usize, 64usize, 64usize);
    let scale = 1.0f32 / (depth as f32).sqrt();
    let mut graph = ir();
    graph.set_opset_import("", 23);
    let q_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
    let k_f8 = graph.create_value(
        DataType::Float8E4M3FN,
        static_shape([1, kv_heads, keys, depth]),
    );
    let v_f8 = graph.create_value(
        DataType::Float8E4M3FN,
        static_shape([1, kv_heads, keys, depth]),
    );
    let mask_i64 = graph.create_value(DataType::Int64, static_shape([1, 1, queries, keys]));
    let zero_i64 = graph.create_value(DataType::Int64, static_shape([]));
    let mask_bool = graph.create_value(DataType::Bool, static_shape([1, 1, queries, keys]));
    let k_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
    let v_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
    graph.set_initializer(
        zero_i64,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    graph.add_input(q_id);
    graph.add_input(k_f8);
    graph.add_input(v_f8);
    graph.add_input(mask_i64);
    graph.add_output(out_id);
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(mask_i64), Some(zero_i64)],
        vec![mask_bool],
    ));
    let mut ck = Node::new(NodeId(1), "Cast", vec![Some(k_f8)], vec![k_f32]);
    ck.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(ck);
    let mut cv = Node::new(NodeId(2), "Cast", vec![Some(v_f8)], vec![v_f32]);
    cv.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cv);
    let mut attn = Node::new(
        NodeId(3),
        "Attention",
        vec![Some(q_id), Some(k_f32), Some(v_f32), Some(mask_bool)],
        vec![out_id],
    );
    attn.attributes
        .insert("scale".into(), Attribute::Float(scale));
    graph.insert_node(attn);

    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let vq: Vec<f32> = (0..heads * queries * depth)
        .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.08)
        .collect();
    let vk: Vec<u8> = (0..kv_heads * keys * depth)
        .map(|i| Float8::E4M3FN.encode((((i * 13 + 7) % 19) as f64 - 9.0) * 0.07, opts))
        .collect();
    let vv: Vec<u8> = (0..kv_heads * keys * depth)
        .map(|i| Float8::E4M3FN.encode((((i * 17 + 3) % 21) as f64 - 10.0) * 0.06, opts))
        .collect();
    let vmask: Vec<i64> = (0..queries * keys)
        .map(|idx| i64::from((idx % keys) <= (idx / keys)))
        .collect();
    let mut actual = vec![0.0_f32; heads * queries * depth];
    kernel.execute(
        &[
            TensorView::new(
                DevicePtr(vq.as_ptr().cast()),
                DataType::Float32,
                &[1, heads, queries, depth],
                &[
                    (heads * queries * depth) as i64,
                    (queries * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vk.as_ptr().cast()),
                DataType::Float8E4M3FN,
                &[1, kv_heads, keys, depth],
                &[
                    (kv_heads * keys * depth) as i64,
                    (keys * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vv.as_ptr().cast()),
                DataType::Float8E4M3FN,
                &[1, kv_heads, keys, depth],
                &[
                    (kv_heads * keys * depth) as i64,
                    (keys * depth) as i64,
                    depth as i64,
                    1,
                ],
                cpu,
            ),
            TensorView::new(
                DevicePtr(vmask.as_ptr().cast()),
                DataType::Int64,
                &[1, 1, queries, keys],
                &[
                    (queries * keys) as i64,
                    (queries * keys) as i64,
                    keys as i64,
                    1,
                ],
                cpu,
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, heads, queries, depth],
            &[
                (heads * queries * depth) as i64,
                (queries * depth) as i64,
                depth as i64,
                1,
            ],
            cpu,
        )],
    )?;
    let mut expected = vec![0.0f32; heads * queries * depth];
    for h in 0..heads {
        let kh = (h * kv_heads) / heads;
        for q in 0..queries {
            let mut scores = vec![f32::NEG_INFINITY; keys];
            let mut max_s = f32::NEG_INFINITY;
            for k in 0..keys {
                if vmask[q * keys + k] == 0 {
                    continue;
                }
                let mut dot = 0.0f32;
                for d in 0..depth {
                    let qv = vq[(h * queries + q) * depth + d];
                    let kv = Float8::E4M3FN.decode(vk[(kh * keys + k) * depth + d]) as f32;
                    dot += qv * kv;
                }
                let s = dot * scale;
                scores[k] = s;
                max_s = max_s.max(s);
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                if s.is_finite() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                } else {
                    *s = 0.0;
                }
            }
            for d in 0..depth {
                let mut acc = 0.0f32;
                for (k, &w) in scores.iter().enumerate() {
                    if w > 0.0 {
                        let vv_f = Float8::E4M3FN.decode(vv[(kh * keys + k) * depth + d]) as f32;
                        acc += (w / sum) * vv_f;
                    }
                }
                expected[(h * queries + q) * depth + d] = acc;
            }
        }
    }
    let tensor_ops = device.supports_tensor_ops()?;
    let tol = if tensor_ops { 2e-3 } else { 1e-4 };
    let max_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < tol,
        "PackedF8E4M3 prefill Attention mismatch: max_diff={max_diff} (tol={tol}, tensor_ops={tensor_ops})"
    );
    Ok(())
}
