use super::*;

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_sparse_indexed_attention_decode_and_prefill_matches_reference() -> anyhow::Result<()> {
    // Keep the entire subgroup active for score and key shuffles even
    // when only a few lanes own value channels. Cover one and four groups.
    for depth in [12, 100, 260] {
        check_sparse_indices(depth, 1024, 513, &[1, 3, 4])?;
    }
    // Cross the old four-row cutoff and the split/prefill boundary
    // with aligned packed readers and a partial final key group.
    check_sparse_indices(128, 1024, 513, &[1, 5, 16, 17])?;
    // Exercise the 32-split merge with a partial last SIMD group.
    // Row three has no valid keys and row zero must match single decode.
    check_sparse_indices(132, 2048, 1024, &[1, 4])?;
    // Uneven bitmap ranges, a partially populated final word, and a
    // sparse domain exceeding the word-scan budget.
    check_sparse_indices(256, 4224, 2051, &[1, 2, 3, 4, 5, 6])?;
    check_sparse_indices(256, 16_384, 2052, &[1, 2, 3, 4, 6])?;
    check_sparse_indices(256, 16_383, 2052, &[1, 4])?;
    check_sparse_indices(256, 16_384, 127, &[1, 4])
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_grouped_sparse_attention_matches_expanded_indices() -> anyhow::Result<()> {
    for size in [2, 4, 32] {
        sparse_case(
            if size == 4 { 128 } else { 100 },
            3071,
            (if size == 32 { 65 } else { 257 }) * size + 3,
            &[1, 4],
            Some(size),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_sparse_packed_value_pairs_match_dense_rows() -> anyhow::Result<()> {
    use crate::attention::{FlatCache, lowering::score_softmax_value_decode_sparse_indexed};
    use half::f16;

    let device = metal_device()?;
    for (keys, rows) in [(512, 1), (512, 4), (1056, 1), (1056, 4)] {
        let mut b = device.builder()?;
        let q = b.input(Tensor::new([1, 16, rows, 256], Scalar::F32)?)?;
        let shape = [1, 2, keys, 256];
        let k = b.input(Tensor::new(shape, Scalar::F32)?)?;
        let indices = b.input(Tensor::new([1, 1, rows, keys], Scalar::I32)?)?;
        let counts = b.input(Tensor::new([1, 1, rows, 4], Scalar::I32)?)?;
        let dense = b.input(Tensor::new(shape, Scalar::F32)?)?;
        let packed = b.input(Tensor::new([1, 1, 1, 2 * keys * 128], Scalar::I32)?)?;
        let packed_k = b.input(Tensor::new([1, 1, 1, 2 * keys * 128], Scalar::I32)?)?;
        let layout = Some((shape, FlatCache::PackedF16));
        let mut outputs = Vec::new();
        for (key, kl, v, vl) in [
            (k.clone(), None, dense, None),
            (k, None, packed.clone(), layout),
            (packed_k, layout, packed, layout),
        ] {
            outputs.push(score_softmax_value_decode_sparse_indexed(
                &mut b,
                q.clone(),
                key,
                indices.clone(),
                counts.clone(),
                0.0625,
                kl,
                v,
                vl,
            )?);
        }
        let executable = b.compile(&outputs)?;
        let keys = keys as usize;
        let pattern = |len: usize, step: usize| {
            (0..len)
                .map(|i| ((i * step % 127) as f32 - 63.) / 64.)
                .collect::<Vec<_>>()
        };
        let rows = rows as usize;
        let q_len = 16 * rows * 256;
        let kv_len = 2 * keys * 256;
        // Distinguish both halves of every vector, the two KV heads and
        // empty splits. The longest row crosses an online softmax tile.
        let values = pattern(kv_len, 19);
        let pack = |values: &[f32]| {
            values
                .chunks_exact(2)
                .map(|pair| {
                    let [lo, hi] =
                        [pair[0], pair[1]].map(|x| u32::from(f16::from_f32(x).to_bits()));
                    f32::from_bits(lo | (hi << 16))
                })
                .collect()
        };
        let key_data = pattern(kv_len, 11);
        let packed = pack(&values);
        let packed_keys = pack(&key_data);
        let indices = (0..rows * keys)
            .map(|i| f32::from_bits((i % keys) as u32))
            .collect();
        let counts = [keys - 1, 0, 1, 33]
            .into_iter()
            .take(rows)
            .flat_map(|n| [f32::from_bits(n as u32), 0., 0., 0.])
            .collect();
        let mut data = vec![
            pattern(q_len, 13),
            key_data,
            indices,
            counts,
            values,
            packed,
            packed_keys,
            vec![0.; q_len],
            vec![0.; q_len],
            vec![0.; q_len],
        ];
        host_run(&executable, &mut data, &[0, 1, 2, 3, 4, 5, 6], &[7, 8, 9])?;
        assert!(data[7].iter().any(|&x| x != 0.));
        for (variant, output) in data[8..].iter().enumerate() {
            for (i, (&a, &b)) in data[7].iter().zip(output).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "keys={keys}, rows={rows}, variant={variant}, index={i}"
                );
            }
        }
    }
    Ok(())
}

fn check_sparse_indices(
    depth: usize,
    keys: usize,
    count: usize,
    windows: &[usize],
) -> anyhow::Result<()> {
    sparse_case(depth, keys, count, windows, None)
}

fn sparse_case(
    depth: usize,
    keys: usize,
    count: usize,
    windows: &[usize],
    group_size: Option<usize>,
) -> anyhow::Result<()> {
    use nxrt_ep_api::float8_cast::{CastAttributes, Float8};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
    };

    let (_path, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    let device = metal_device()?;
    let tensor_ops = device.supports_tensor_ops()?;
    let opts =
        CastAttributes::defaults(19).resolve("Cast", DataType::Float32, DataType::Float8E4M3FN)?;
    let cpu = DeviceId::cpu();

    let (heads, kv_heads) = (16usize, 2usize);
    let scale = 1.0f32 / (depth as f32).sqrt();

    let vk: Vec<u8> = (0..kv_heads * keys * depth)
        .map(|i| Float8::E4M3FN.encode((((i * 13 + 7) % 19) as f64 - 9.0) * 0.07, opts))
        .collect();
    let vv: Vec<u8> = (0..kv_heads * keys * depth)
        .map(|i| Float8::E4M3FN.encode((((i * 17 + 3) % 21) as f64 - 10.0) * 0.06, opts))
        .collect();

    let mut first_row = Vec::new();
    for &queries in windows {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        let q_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
        let k_f8 = graph.create_value(
            DataType::Float8E4M3FN,
            static_shape([1, kv_heads, keys, depth]),
        );
        let v_f8 = graph.create_value(
            DataType::Float8E4M3FN,
            static_shape([1, kv_heads, keys, depth]),
        );
        let idx_id = graph.create_value(DataType::Int64, static_shape([1, queries, count]));
        graph.add_input(q_id);
        graph.add_input(k_f8);
        graph.add_input(v_f8);

        let add_i64_scalar = |g: &mut Graph, val: i64| {
            let id = g.create_value(DataType::Int64, static_shape([]));
            g.set_initializer(
                id,
                WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![],
                    val.to_le_bytes().to_vec(),
                ))),
            );
            id
        };
        let input_len = group_size.map_or(count, |size| (count - 3) / size);
        let mut host_groups = Vec::new();
        let mut expanded_indices = Vec::new();
        if let Some(size) = group_size {
            graph.set_opset_import(String::new(), 29);
            // Keep plain grouped cases alongside a masked group expansion.
            let with_scores = size == 4;
            let mut scores = Vec::new();
            let mut tail = Vec::new();
            for q in 0..queries {
                for j in 0..input_len {
                    let group = if q == 3 {
                        -1
                    } else {
                        match j {
                            0 => ((keys - 1) / size) as i64,
                            1 => 1_i64 << 32,
                            2 => 1_i64 << 30,
                            3 => -2,
                            _ => 1 + ((j + q) % 11) as i64,
                        }
                    };
                    host_groups.push(group);
                    let masked = with_scores && (j == 0 || group == 5 || q == 2);
                    scores.push(if masked {
                        f32::NEG_INFINITY
                    } else if group == 6 {
                        f32::NAN
                    } else {
                        0.0
                    });
                    let group = if masked { -1 } else { group };
                    expanded_indices
                        .extend((0..size).map(|i| (group * size as i64 + i as i64).max(-1)));
                }
                let last = if q == 3 {
                    [-1; 3]
                } else {
                    [keys as i64 - 1, -1, keys as i64 - 9]
                };
                tail.extend(last);
                expanded_indices.extend(last);
            }
            let groups = graph.create_value(DataType::Int64, static_shape([1, queries, input_len]));
            graph.add_input(groups);
            let mut constant = |dims: Vec<usize>, data: Vec<i64>| {
                let id = graph.create_value(DataType::Int64, static_shape(dims.clone()));
                graph.set_initializer(
                    id,
                    WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                        DataType::Int64,
                        dims,
                        data.into_iter().flat_map(i64::to_le_bytes).collect(),
                    ))),
                );
                id
            };
            let tail = constant(vec![1, queries, 3], tail);
            let offsets = constant(vec![size], (0..size as i64).collect());
            let axes = constant(vec![1], vec![-1]);
            let dims = constant(vec![3], vec![0, 0, (count - 3) as i64]);
            let factor = add_i64_scalar(&mut graph, size as i64);
            let sentinel = add_i64_scalar(&mut graph, -1);
            let mut x = groups;
            if with_scores {
                let shape = [1, queries, input_len];
                let score = graph.create_value(DataType::Float32, static_shape(shape));
                let scalar = graph.create_value(DataType::Float32, static_shape([]));
                for (id, dims, bytes) in [
                    (
                        score,
                        shape.to_vec(),
                        scores.into_iter().flat_map(f32::to_le_bytes).collect(),
                    ),
                    (scalar, vec![], f32::NEG_INFINITY.to_le_bytes().to_vec()),
                ] {
                    graph.set_initializer(
                        id,
                        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                            DataType::Float32,
                            dims,
                            bytes,
                        ))),
                    );
                }
                let invalid = graph.create_value(DataType::Bool, static_shape(shape));
                graph.insert_node(Node::new(
                    NodeId(18),
                    "Equal",
                    vec![Some(score), Some(scalar)],
                    vec![invalid],
                ));
                x = graph.create_value(DataType::Int64, static_shape(shape));
                graph.insert_node(Node::new(
                    NodeId(19),
                    "Where",
                    vec![Some(invalid), Some(sentinel), Some(groups)],
                    vec![x],
                ));
            }
            for (i, (op, y, shape)) in [
                ("Unsqueeze", axes, vec![1, queries, input_len, 1]),
                ("Mul", factor, vec![1, queries, input_len, 1]),
                ("Add", offsets, vec![1, queries, input_len, size]),
                ("Max", sentinel, vec![1, queries, input_len, size]),
                ("Reshape", dims, vec![1, queries, count - 3]),
            ]
            .into_iter()
            .enumerate()
            {
                let out = graph.create_value(DataType::Int64, static_shape(shape));
                graph.insert_node(Node::new(
                    NodeId(20 + i as u32),
                    op,
                    vec![Some(x), Some(y)],
                    vec![out],
                ));
                x = out;
            }
            let mut concat = Node::new(
                NodeId(25),
                "Concat",
                vec![Some(x), Some(tail)],
                vec![idx_id],
            );
            concat.attributes.insert("axis".into(), Attribute::Int(-1));
            graph.insert_node(concat);
        } else {
            graph.add_input(idx_id);
        }
        let zero = add_i64_scalar(&mut graph, 0);
        let width_c = add_i64_scalar(&mut graph, keys as i64);
        let last_c = add_i64_scalar(&mut graph, (keys - 1) as i64);
        let shape_val = graph.create_value(DataType::Int64, static_shape([3]));
        graph.set_initializer(
            shape_val,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![3],
                [1i64, queries as i64, keys as i64]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            ))),
        );
        let unsq_axes = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            unsq_axes,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                1i64.to_le_bytes().to_vec(),
            ))),
        );

        let empty = graph.create_value(DataType::Int64, static_shape([1, queries, keys]));
        let mut cos = Node::new(
            NodeId(0),
            "ConstantOfShape",
            vec![Some(shape_val)],
            vec![empty],
        );
        cos.attributes.insert(
            "value".into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                0i64.to_le_bytes().to_vec(),
            )),
        );
        graph.insert_node(cos);
        let low = graph.create_value(DataType::Bool, static_shape([1, queries, count]));
        graph.insert_node(Node::new(
            NodeId(1),
            "GreaterOrEqual",
            vec![Some(idx_id), Some(zero)],
            vec![low],
        ));
        let high = graph.create_value(DataType::Bool, static_shape([1, queries, count]));
        graph.insert_node(Node::new(
            NodeId(2),
            "Less",
            vec![Some(idx_id), Some(width_c)],
            vec![high],
        ));
        let valid = graph.create_value(DataType::Bool, static_shape([1, queries, count]));
        graph.insert_node(Node::new(
            NodeId(3),
            "And",
            vec![Some(low), Some(high)],
            vec![valid],
        ));
        let updates = graph.create_value(DataType::Int64, static_shape([1, queries, count]));
        let mut c_upd = Node::new(NodeId(4), "Cast", vec![Some(valid)], vec![updates]);
        c_upd
            .attributes
            .insert("to".into(), Attribute::Int(DataType::Int64 as i64));
        graph.insert_node(c_upd);
        let clo = graph.create_value(DataType::Int64, static_shape([1, queries, count]));
        graph.insert_node(Node::new(
            NodeId(5),
            "Max",
            vec![Some(idx_id), Some(zero)],
            vec![clo],
        ));
        let safe = graph.create_value(DataType::Int64, static_shape([1, queries, count]));
        graph.insert_node(Node::new(
            NodeId(6),
            "Min",
            vec![Some(clo), Some(last_c)],
            vec![safe],
        ));
        let counts = graph.create_value(DataType::Int64, static_shape([1, queries, keys]));
        let mut sc = Node::new(
            NodeId(7),
            "ScatterElements",
            vec![Some(empty), Some(safe), Some(updates)],
            vec![counts],
        );
        sc.attributes.insert("axis".into(), Attribute::Int(-1));
        sc.attributes
            .insert("reduction".into(), Attribute::String(b"add".to_vec()));
        graph.insert_node(sc);
        let vis = graph.create_value(DataType::Bool, static_shape([1, queries, keys]));
        graph.insert_node(Node::new(
            NodeId(8),
            "Greater",
            vec![Some(counts), Some(zero)],
            vec![vis],
        ));
        let mask_4d = graph.create_value(DataType::Bool, static_shape([1, 1, queries, keys]));
        graph.insert_node(Node::new(
            NodeId(9),
            "Unsqueeze",
            vec![Some(vis), Some(unsq_axes)],
            vec![mask_4d],
        ));

        let k_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
        let mut ck = Node::new(NodeId(10), "Cast", vec![Some(k_f8)], vec![k_f32]);
        ck.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(ck);
        let v_f32 = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, depth]));
        let mut cv = Node::new(NodeId(11), "Cast", vec![Some(v_f8)], vec![v_f32]);
        cv.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cv);

        let out_id =
            graph.create_value(DataType::Float32, static_shape([1, heads, queries, depth]));
        let mut attn = Node::new(
            NodeId(12),
            "Attention",
            vec![Some(q_id), Some(k_f32), Some(v_f32), Some(mask_4d)],
            vec![out_id],
        );
        attn.attributes
            .insert("scale".into(), Attribute::Float(scale));
        graph.insert_node(attn);
        graph.add_output(out_id);

        let vq: Vec<f32> = (0..heads * queries * depth)
            .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.08)
            .collect();
        let mut host_idx = vec![-1i64; queries * count];
        for q in 0..queries {
            if q == 3 {
                // All-invalid row must produce exact zeros.
                continue;
            }
            for c in 0..count {
                host_idx[q * count + c] = if c < 8 {
                    [
                        0,
                        31,
                        32,
                        31,
                        1_i64 << 32,
                        keys as i64 - 1,
                        (1_i64 << 32) + 1,
                        0,
                    ][c]
                } else if c % 11 == 0 {
                    -5
                } else if c % 13 == 0 {
                    keys as i64 + 7
                } else if c % 7 == 0 {
                    // Duplicate an earlier index
                    ((q * 37 + (c / 2) * 19) % keys) as i64
                } else {
                    ((q * 53 + (count - 1 - c) * 29) % keys) as i64
                };
            }
        }
        let feed = if group_size.is_some() {
            host_idx = expanded_indices;
            &host_groups
        } else {
            &host_idx
        };
        #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
        let graph = crate::drift::graph::replay::planned_with_inputs(
            graph,
            "SparseAttention",
            &[
                &float_bytes(&vq),
                &vk,
                &vv,
                &feed
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect::<Vec<_>>(),
            ],
        )?;
        #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
        if let Some(size) = group_size {
            assert!(
                graph
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "SparseAttention"
                        && n.inputs().len() == if size == 4 { 6 } else { 5 }
                        && n.attr("group_size").and_then(Attribute::as_int) == Some(size as i64))
            );
        }
        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
        let mut actual = vec![0.0f32; heads * queries * depth];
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
                    DevicePtr(feed.as_ptr().cast()),
                    DataType::Int64,
                    &[1, queries, input_len],
                    &[(queries * input_len) as i64, input_len as i64, 1],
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
        for q in 0..queries {
            let mut uniq: Vec<usize> = host_idx[q * count..(q + 1) * count]
                .iter()
                .copied()
                .filter(|&k| k >= 0 && (k as usize) < keys)
                .map(|k| k as usize)
                .collect();
            uniq.sort_unstable();
            uniq.dedup();
            if uniq.is_empty() {
                continue;
            }
            for h in 0..heads {
                let kh = (h * kv_heads) / heads;
                let mut scores = Vec::with_capacity(uniq.len());
                let mut max_s = f32::NEG_INFINITY;
                for &k in &uniq {
                    let mut dot = 0.0f32;
                    for d in 0..depth {
                        let qv = vq[(h * queries + q) * depth + d];
                        let kv = Float8::E4M3FN.decode(vk[(kh * keys + k) * depth + d]) as f32;
                        dot += qv * kv;
                    }
                    let s = dot * scale;
                    scores.push(s);
                    max_s = max_s.max(s);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..depth {
                    let mut acc = 0.0f32;
                    for (&k, &w) in uniq.iter().zip(&exps) {
                        let vv_f = Float8::E4M3FN.decode(vv[(kh * keys + k) * depth + d]) as f32;
                        acc += (w / sum) * vv_f;
                    }
                    expected[(h * queries + q) * depth + d] = acc;
                }
            }
        }
        // Head zero, row zero has identical inputs in each graph. Check
        // that the verifier preserves the single-row reduction bit for bit.
        if queries == 1 {
            first_row.extend(actual[..depth].iter().map(|x| x.to_bits()));
        } else if queries <= 16 {
            assert!(
                actual[..depth]
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(first_row.iter().copied()),
                "first sparse row changed with {queries} queries"
            );
        }
        let tol = if queries > 16 && tensor_ops {
            2e-3
        } else {
            1e-4
        };
        assert!(
            actual.iter().all(|v| v.is_finite()),
            "sparse-indexed Attention produced nonfinite output (queries={queries}, tensor_ops={tensor_ops})"
        );
        let max_diff = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < tol,
            "sparse-indexed Attention mismatch (queries={queries}, tensor_ops={tensor_ops}): max_diff={max_diff} (tol={tol})"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_half_direct_and_splitk_gemm_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, packed_matmul::HALF_OP, static_shape,
    };

    let device = metal_device()?;
    let tensor_ops = device.supports_tensor_ops()?;

    // Covers:
    // - (32, 32) tile with odd rows & odd columns (cols % 4 != 0)
    // - (64, 32) tile with tail rows & tail cols + shared activation packing reuse
    // - (64, 64) tile with tail rows & tail cols
    // - Split-K3 (depth=12288, rows=37, cols=64) and Split-K4 (depth=8192, rows=64, cols=32)
    let cases = [
        (17usize, 19usize, 128usize, false),
        (55, 45, 128, true),
        (135, 70, 128, false),
        (37, 64, 12288, false),
        (64, 32, 8192, false),
    ];

    for dtype in [DataType::BFloat16, DataType::Float16] {
        for &(rows, cols, depth, dual_projection) in &cases {
            let make_weights = |seed: usize| -> (Vec<u8>, Vec<f32>) {
                let mut bytes = Vec::with_capacity(cols * depth * 2);
                let mut f32s = vec![0.0f32; cols * depth];
                for c in 0..cols {
                    for k in 0..depth {
                        let raw = (((c * 17 + k * 13 + seed * 7) % 19) as f32 - 9.0) * 0.02;
                        let (bits, exact) = if dtype == DataType::BFloat16 {
                            let b = half::bf16::from_f32(raw);
                            (b.to_bits(), b.to_f32())
                        } else {
                            let h = half::f16::from_f32(raw);
                            (h.to_bits(), h.to_f32())
                        };
                        bytes.extend_from_slice(&bits.to_le_bytes());
                        f32s[c * depth + k] = exact;
                    }
                }
                (bytes, f32s)
            };

            let (w0_bytes, w0_f32) = make_weights(1);
            let mut bw0 = device.allocate(w0_bytes.len(), true)?;
            bw0.host_bytes()?.copy_from_slice(&w0_bytes);

            let mut graph = ir();
            graph.set_opset_import(RUNTIME_DOMAIN, 1);
            let x_id = graph.create_value(DataType::Float32, static_shape([1, rows, depth]));
            let w0_id = graph.create_value(dtype, static_shape([cols, depth]));
            let y0_id = graph.create_value(DataType::Float32, static_shape([1, rows, cols]));
            graph.add_input(x_id);
            graph.add_input(w0_id);
            graph.add_output(y0_id);
            let mut n0 = Node::new(
                NodeId(0),
                HALF_OP,
                vec![Some(x_id), Some(w0_id)],
                vec![y0_id],
            );
            n0.set_domain(RUNTIME_DOMAIN);
            n0.version = Some(1);
            n0.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![cols as i64, depth as i64]),
            );
            n0.attributes
                .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
            graph.insert_node(n0);

            let second = if dual_projection {
                let (w1_bytes, w1_f32) = make_weights(2);
                let mut bw1 = device.allocate(w1_bytes.len(), true)?;
                bw1.host_bytes()?.copy_from_slice(&w1_bytes);
                let w1_id = graph.create_value(dtype, static_shape([cols, depth]));
                let y1_id = graph.create_value(DataType::Float32, static_shape([1, rows, cols]));
                graph.add_input(w1_id);
                graph.add_output(y1_id);
                let mut n1 = Node::new(
                    NodeId(1),
                    HALF_OP,
                    vec![Some(x_id), Some(w1_id)],
                    vec![y1_id],
                );
                n1.set_domain(RUNTIME_DOMAIN);
                n1.version = Some(1);
                n1.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![cols as i64, depth as i64]),
                );
                n1.attributes
                    .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
                graph.insert_node(n1);
                Some((bw1, w1_bytes.len(), w1_f32))
            } else {
                None
            };

            let executable = crate::drift::graph::compile(&device, &graph)?;
            let vx: Vec<f32> = (0..rows * depth)
                .map(|i| (((i * 29 + 5) % 17) as f32 - 8.0) * 0.02)
                .collect();
            let vx_quant: Vec<f32> = vx
                .iter()
                .map(|&v| {
                    if dtype == DataType::BFloat16 {
                        half::bf16::from_f32(v).to_f32()
                    } else {
                        half::f16::from_f32(v).to_f32()
                    }
                })
                .collect();
            let bx = shared(&device, &vx)?;
            let mut by0 = shared(&device, &vec![f32::NAN; rows * cols])?;
            let mut by1 = if second.is_some() {
                Some(shared(&device, &vec![f32::NAN; rows * cols])?)
            } else {
                None
            };

            if let (Some((bw1, w1_len, _)), Some(by1_buf)) = (&second, &mut by1) {
                device.execute(&[Dispatch {
                    executable: &executable,
                    inputs: &[
                        bx.span(0..vx.len() * 4)?,
                        bw0.span(0..w0_bytes.len())?,
                        bw1.span(0..*w1_len)?,
                    ],
                    outputs: &[
                        by0.span(0..rows * cols * 4)?,
                        by1_buf.span(0..rows * cols * 4)?,
                    ],
                }])?;
            } else {
                device.execute(&[Dispatch {
                    executable: &executable,
                    inputs: &[bx.span(0..vx.len() * 4)?, bw0.span(0..w0_bytes.len())?],
                    outputs: &[by0.span(0..rows * cols * 4)?],
                }])?;
            }

            let compute_ref = |w_f32: &[f32]| -> Vec<f32> {
                let mut expected = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        let mut acc = 0.0f32;
                        for k in 0..depth {
                            acc += vx_quant[r * depth + k] * w_f32[c * depth + k];
                        }
                        expected[r * cols + c] = acc;
                    }
                }
                expected
            };

            let tol = if depth >= 8192 {
                2e-2
            } else if dtype == DataType::BFloat16 {
                5e-3
            } else {
                2e-3
            };
            let exp0 = compute_ref(&w0_f32);
            let diff0 = max_abs_difference(by0.host_bytes()?, &exp0);
            assert!(
                diff0.is_finite() && diff0 < tol,
                "direct/splitK GEMM mismatch (dtype={dtype:?}, rows={rows}, cols={cols}, depth={depth}, tensor_ops={tensor_ops}): max_abs={diff0} (tol={tol})"
            );
            if let (Some((_, _, w1_f32)), Some(by1_buf)) = (&second, &mut by1) {
                let exp1 = compute_ref(w1_f32);
                let diff1 = max_abs_difference(by1_buf.host_bytes()?, &exp1);
                assert!(
                    diff1.is_finite() && diff1 < tol,
                    "dual-projection cached pack_half_rowmajor mismatch (dtype={dtype:?}): max_abs={diff1} (tol={tol})"
                );
            }
        }
    }
    Ok(())
}
