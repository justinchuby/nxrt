use super::*;

pub(super) fn check_split_k_flash_decode(keys: usize, dim: usize) -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let (heads, kv_heads) = (4usize, 2usize);
    let mut graph = ir();
    graph.set_opset_import(String::new(), 23);
    let q = graph.create_value(DataType::Float32, static_shape([1, heads, 1, dim]));
    let k = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, dim]));
    let v = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, dim]));
    let mask_f32 = graph.create_value(DataType::Float32, static_shape([1, 1, 1, keys]));
    let zero = graph.create_value(DataType::Float32, static_shape([1]));
    graph.set_initializer(
        zero,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![1],
                0.0f32.to_le_bytes().to_vec(),
            )
            .into(),
        ),
    );
    let mask = graph.create_value(DataType::Bool, static_shape([1, 1, 1, keys]));
    let out = graph.create_value(DataType::Float32, static_shape([1, heads, 1, dim]));
    for id in [q, k, v, mask_f32] {
        graph.add_input(id);
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(mask_f32), Some(zero)],
        vec![mask],
    ));
    let node = Node::new(
        NodeId(1),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![out],
    );
    graph.insert_node(node);
    graph.add_output(out);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let scale = 1.0f32 / (dim as f32).sqrt();
    let vq: Vec<f32> = (0..heads * dim)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.1)
        .collect();
    let vk: Vec<f32> = (0..kv_heads * keys * dim)
        .map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.08)
        .collect();
    let vv: Vec<f32> = (0..kv_heads * keys * dim)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.12)
        .collect();
    // Sparse mask touching multiple splits with gaps (empty 16-token tiles).
    let mask_bools: Vec<bool> = (0..keys)
        .map(|t| (t < 37) || (160..210).contains(&t) || (410..465).contains(&t))
        .collect();
    let mask_words: Vec<f32> = mask_bools
        .iter()
        .map(|&b| if b { 1.0 } else { 0.0 })
        .collect();

    let mut expected = vec![0.0f32; heads * dim];
    let group = heads / kv_heads;
    for h in 0..heads {
        let kh = h / group;
        let q_row = &vq[h * dim..(h + 1) * dim];
        let mut scores = vec![f32::NEG_INFINITY; keys];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..keys {
            if !mask_bools[t] {
                continue;
            }
            let k_row = &vk[(kh * keys + t) * dim..(kh * keys + t + 1) * dim];
            let s: f32 = q_row.iter().zip(k_row).map(|(&a, &b)| a * b).sum::<f32>() * scale;
            scores[t] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut denom = 0.0f32;
        let mut probs = vec![0.0f32; keys];
        for t in 0..keys {
            if mask_bools[t] {
                let p = (scores[t] - max_s).exp();
                probs[t] = p;
                denom += p;
            }
        }
        for d in 0..dim {
            let mut acc = 0.0f32;
            for t in 0..keys {
                if probs[t] != 0.0 {
                    acc += (probs[t] / denom) * vv[(kh * keys + t) * dim + d];
                }
            }
            expected[h * dim + d] = acc;
        }
    }

    let bq = shared(&device, &vq)?;
    let bk = shared(&device, &vk)?;
    let bv = shared(&device, &vv)?;
    let bm = shared(&device, &mask_words)?;
    let mut bo = device.allocate(heads * dim * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            bq.span(0..vq.len() * 4)?,
            bk.span(0..vk.len() * 4)?,
            bv.span(0..vv.len() * 4)?,
            bm.span(0..mask_words.len() * 4)?,
        ],
        outputs: &[bo.span(0..heads * dim * 4)?],
    }])?;
    assert!(
        max_abs_difference(bo.host_bytes()?, &expected) < 1e-4,
        "Split-K FlashDecoding output mismatch for {keys} keys and head width {dim}"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_q8_prefill_gemm_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, dequantize_packed::Format,
        packed_matmul::OP, static_shape,
    };

    let device = metal_device()?;
    let depth = 128usize;
    let blocks = depth / 32;
    // Cross the tiled dispatch boundary and both sides of the 256-tile
    // cutoff. Partial rows and columns must agree with scalar FP32.
    for (cols, cases) in [
        (
            40usize,
            &[3usize, 4, 5, 6, 7, 8, 9, 10, 16, 63, 64, 100][..],
        ),
        (964, &[960, 961]),
    ] {
        let mut weights_bytes = Vec::with_capacity(cols * blocks * 34);
        let mut weights_f32 = vec![0.0f32; cols * depth];
        for c in 0..cols {
            for b in 0..blocks {
                let scale = half::f16::from_f32(0.02 + ((c * 7 + b * 3) % 11) as f32 * 0.005);
                weights_bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
                let scale_f = scale.to_f32();
                for i in 0..32 {
                    let q = (((c * 13 + b * 17 + i * 5) % 21) as i8) - 10;
                    weights_bytes.push(q as u8);
                    weights_f32[c * depth + b * 32 + i] = q as f32 * scale_f;
                }
            }
        }
        let mut bw = device.allocate(weights_bytes.len(), true)?;
        bw.host_bytes()?.copy_from_slice(&weights_bytes);

        for &rows in cases {
            let mut graph = ir();
            graph.set_opset_import(RUNTIME_DOMAIN, 1);
            let x_id = graph.create_value(DataType::Float32, static_shape([1, rows, depth]));
            let w_id = graph.create_value(DataType::Uint8, static_shape([weights_bytes.len()]));
            let y_id = graph.create_value(DataType::Float32, static_shape([1, rows, cols]));
            graph.add_input(x_id);
            graph.add_input(w_id);
            graph.add_output(y_id);
            let mut node = Node::new(NodeId(0), OP, vec![Some(x_id), Some(w_id)], vec![y_id]);
            node.set_domain(RUNTIME_DOMAIN);
            node.version = Some(1);
            node.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![cols as i64, depth as i64]),
            );
            node.attributes.insert(
                "format".into(),
                Attribute::String(Format::Q8_0.name().into()),
            );
            graph.insert_node(node);

            let executable = crate::drift::graph::compile(&device, &graph)?;
            let vx: Vec<f32> = (0..rows * depth)
                .map(|i| (((i * 37) % 19) as f32 - 9.0) * 0.1)
                .collect();
            // The input sequence repeats every 19 rows.
            let mut reference = vec![0.0f32; rows.min(19) * cols];
            for r in 0..rows.min(19) {
                for c in 0..cols {
                    for k in 0..depth {
                        reference[r * cols + c] += vx[r * depth + k] * weights_f32[c * depth + k];
                    }
                }
            }
            let expected: Vec<_> = reference
                .iter()
                .copied()
                .cycle()
                .take(rows * cols)
                .collect();
            let bx = shared(&device, &vx)?;
            let mut by = device.allocate(rows * cols * 4, true)?;
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &[bx.span(0..vx.len() * 4)?, bw.span(0..weights_bytes.len())?],
                outputs: &[by.span(0..rows * cols * 4)?],
            }])?;
            let diff = max_abs_difference(by.host_bytes()?, &expected);
            assert!(
                diff < 1e-5,
                "FP32 Q8_0 prefill {rows}x{cols}x{depth} differs from scalar reference by {diff}, expected < 1e-5"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_half_prefill_gemm_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, packed_matmul::HALF_OP, static_shape,
    };

    let device = metal_device()?;
    if std::env::var_os("NXRT_DRIFT_METAL_DISABLE_TENSOR").is_some() {
        assert!(
            !device.supports_tensor_ops()?,
            "tensor override was ignored"
        );
    }
    for dtype in [DataType::BFloat16, DataType::Float16] {
        // Short rows exercise unsplit and 2/4/8-way reduction with a tail slice.
        for (rows, cols, depth) in [
            (3usize, 17usize, 128usize),
            (3, 17, 256),
            (3, 17, 1024),
            (3, 17, 2048),
            (70, 40, 128),
            (11, 1, 128),
            (11, 5, 128),
            (137, 131, 128),
            (256, 256, 128),
        ] {
            let mut weights_bytes = Vec::with_capacity(cols * depth * 2);
            let mut weights_f32 = vec![0.0f32; cols * depth];
            for c in 0..cols {
                for k in 0..depth {
                    let raw = (((c * 17 + k * 13) % 23) as f32 - 11.0) * 0.05;
                    let (bits, exact) = if dtype == DataType::BFloat16 {
                        let b = half::bf16::from_f32(raw);
                        (b.to_bits(), b.to_f32())
                    } else {
                        let h = half::f16::from_f32(raw);
                        (h.to_bits(), h.to_f32())
                    };
                    weights_bytes.extend_from_slice(&bits.to_le_bytes());
                    weights_f32[c * depth + k] = exact;
                }
            }
            let mut bw = device.allocate(weights_bytes.len(), true)?;
            bw.host_bytes()?.copy_from_slice(&weights_bytes);

            let mut graph = ir();
            graph.set_opset_import(RUNTIME_DOMAIN, 1);
            let x_id = graph.create_value(DataType::Float32, static_shape([1, rows, depth]));
            let w_id = graph.create_value(dtype, static_shape([cols, depth]));
            let y_id = graph.create_value(DataType::Float32, static_shape([1, rows, cols]));
            graph.add_input(x_id);
            graph.add_input(w_id);
            graph.add_output(y_id);
            let mut node = Node::new(NodeId(0), HALF_OP, vec![Some(x_id), Some(w_id)], vec![y_id]);
            node.set_domain(RUNTIME_DOMAIN);
            node.version = Some(1);
            node.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![cols as i64, depth as i64]),
            );
            node.attributes
                .insert("weight_dtype".into(), Attribute::Int(dtype as i64));
            graph.insert_node(node);

            let executable = crate::drift::graph::compile(&device, &graph)?;
            let vx: Vec<f32> = (0..rows * depth)
                .map(|i| (((i * 29 + 3) % 19) as f32 - 9.0) * 0.1)
                .collect();
            let mut expected = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let mut acc = 0.0f32;
                    for k in 0..depth {
                        acc += vx[r * depth + k] * weights_f32[c * depth + k];
                    }
                    expected[r * cols + c] = acc;
                }
            }
            let bx = shared(&device, &vx)?;
            let mut by = device.allocate(rows * cols * 4, true)?;
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &[bx.span(0..vx.len() * 4)?, bw.span(0..weights_bytes.len())?],
                outputs: &[by.span(0..rows * cols * 4)?],
            }])?;
            let tensor_ops = device.supports_tensor_ops()?;
            let diff = max_abs_difference(by.host_bytes()?, &expected);
            let tol = if !tensor_ops || rows >= 128 {
                1e-4
            } else if dtype == DataType::BFloat16 {
                3e-2
            } else {
                5e-3
            };
            assert!(
                diff < tol,
                "half prefill GEMM mismatch for dtype={dtype:?} rows={rows} cols={cols}: max_abs={diff} (tol={tol}, tensor_ops={tensor_ops})"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_linear_attention_prefill_tiled_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let (seq, heads, dk, dv) = (16usize, 4usize, 128usize, 128usize);
    let scale = 1.0f32 / (dk as f32).sqrt();

    let mut graph = ir();
    graph.set_opset_import(String::new(), 23);
    graph.set_opset_import("com.microsoft", 1);
    let q_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads * dk]));
    let k_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads * dk]));
    let v_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads * dv]));
    let past_id = graph.create_value(DataType::Float32, static_shape([1, heads, dk, dv]));
    let decay_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads]));
    let beta_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, seq, heads * dv]));
    let present_id = graph.create_value(DataType::Float32, static_shape([1, heads, dk, dv]));
    for id in [q_id, k_id, v_id, past_id, decay_id, beta_id] {
        graph.add_input(id);
    }
    graph.add_output(out_id);
    graph.add_output(present_id);
    let mut la = Node::new(
        NodeId(0),
        "LinearAttention",
        vec![
            Some(q_id),
            Some(k_id),
            Some(v_id),
            Some(past_id),
            Some(decay_id),
            Some(beta_id),
        ],
        vec![out_id, present_id],
    );
    la.set_domain("com.microsoft");
    la.version = Some(1);
    la.attributes
        .insert("q_num_heads".into(), Attribute::Int(heads as i64));
    la.attributes
        .insert("kv_num_heads".into(), Attribute::Int(heads as i64));
    la.attributes.insert(
        "update_rule".into(),
        Attribute::String("gated_delta".into()),
    );
    la.attributes
        .insert("scale".into(), Attribute::Float(scale));
    graph.insert_node(la);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let vq: Vec<f32> = (0..seq * heads * dk)
        .map(|i| (((i * 17) % 13) as f32 - 6.0) * 0.04)
        .collect();
    let vk: Vec<f32> = (0..seq * heads * dk)
        .map(|i| (((i * 23) % 11) as f32 - 5.0) * 0.04)
        .collect();
    let vv: Vec<f32> = (0..seq * heads * dv)
        .map(|i| (((i * 29) % 15) as f32 - 7.0) * 0.05)
        .collect();
    let vpast: Vec<f32> = (0..heads * dk * dv)
        .map(|i| (((i * 31) % 9) as f32 - 4.0) * 0.02)
        .collect();
    let vdecay: Vec<f32> = (0..seq * heads)
        .map(|i| -0.05 - ((i * 7) % 5) as f32 * 0.03)
        .collect();
    let vbeta: Vec<f32> = (0..seq * heads)
        .map(|i| 0.1 + ((i * 11) % 7) as f32 * 0.05)
        .collect();

    let mut expected_state = vpast.clone();
    let mut expected_out = vec![0.0f32; seq * heads * dv];
    for t in 0..seq {
        for h in 0..heads {
            let factor = vdecay[t * heads + h].exp();
            let beta = vbeta[t * heads + h];
            let st_base = h * dk * dv;
            let mut retrieved = vec![0.0f32; dv];
            for d in 0..dk {
                let k = vk[(t * heads + h) * dk + d];
                for j in 0..dv {
                    let s = expected_state[st_base + d * dv + j] * factor;
                    expected_state[st_base + d * dv + j] = s;
                    retrieved[j] += s * k;
                }
            }
            let mut update = vec![0.0f32; dv];
            for j in 0..dv {
                update[j] = (vv[(t * heads + h) * dv + j] - retrieved[j]) * beta;
            }
            for d in 0..dk {
                let k = vk[(t * heads + h) * dk + d];
                let q = vq[(t * heads + h) * dk + d];
                for j in 0..dv {
                    let s = expected_state[st_base + d * dv + j] + update[j] * k;
                    expected_state[st_base + d * dv + j] = s;
                    expected_out[(t * heads + h) * dv + j] += s * q;
                }
            }
            for j in 0..dv {
                expected_out[(t * heads + h) * dv + j] *= scale;
            }
        }
    }

    let bq = shared(&device, &vq)?;
    let bk = shared(&device, &vk)?;
    let bv = shared(&device, &vv)?;
    let bp = shared(&device, &vpast)?;
    let bd = shared(&device, &vdecay)?;
    let bb = shared(&device, &vbeta)?;
    let mut bo = device.allocate(expected_out.len() * 4, true)?;
    let mut bpres = device.allocate(expected_state.len() * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            bq.span(0..vq.len() * 4)?,
            bk.span(0..vk.len() * 4)?,
            bv.span(0..vv.len() * 4)?,
            bp.span(0..vpast.len() * 4)?,
            bd.span(0..vdecay.len() * 4)?,
            bb.span(0..vbeta.len() * 4)?,
        ],
        outputs: &[
            bo.span(0..expected_out.len() * 4)?,
            bpres.span(0..expected_state.len() * 4)?,
        ],
    }])?;
    assert!(
        max_abs_difference(bo.host_bytes()?, &expected_out) < 1e-4,
        "Tiled LinearAttention prefill output mismatch"
    );
    assert!(
        max_abs_difference(bpres.host_bytes()?, &expected_state) < 1e-4,
        "Tiled LinearAttention prefill present state mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_topk_rolling_large_channels_matches_reference() -> anyhow::Result<()> {
    let device = metal_device()?;
    for (rows, channels, k, masked_from) in [
        (1usize, 4096usize, 512usize, 2600usize),
        (1, 8192, 1024, 4100),
        (3, 2081, 512, 2048),
        (3, 8225, 512, 8192),
        (3, 8225, 257, 0),
        (3, 32769, 512, 32768),
        (1, 65_536, 512, 65_536),
        (2, 65_536, 64, 65_536),
        (3, 65_537, 19, 64_000),
        (4, 131_075, 20, 131_075),
    ] {
        // Include exact ties and a masked -inf suffix to exercise tie-breaking
        // and multi-chunk bitonic rolling merges.
        let scores: Vec<f32> = (0..rows * channels)
            .map(|i| {
                if i % channels >= masked_from {
                    f32::NEG_INFINITY
                } else {
                    (((i * 97 + 13) % 251) as f32 - 125.0) * 0.25
                }
            })
            .collect();
        check_topk(&device, &scores, channels, k, true)?;
    }
    // Exercise the zero-, one- and 32-key shortcuts in the first split.
    // A later hit still needs merging. A NaN worse than the mask must
    // leave the first K ranks even when it occurs in the first subgroup.
    for largest in [true, false] {
        let sign = if largest { 1.0 } else { -1.0 };
        let channels = 8225;
        let mut scores = vec![-sign * f32::INFINITY; channels * 5];
        scores[channels] = sign;
        scores[2 * channels + 31] = sign;
        scores[2 * channels + 512] = 2.0 * sign;
        scores[3 * channels + 32] = sign;
        scores[4 * channels + 1] = if largest { -f32::NAN } else { f32::NAN };
        check_topk(&device, &scores, channels, 512, largest)?;
    }
    // Only the last vector of the second 1024-rank block in split zero
    // beats the threshold. Its hit must reach every subgroup, including
    // when a wide workgroup has more subgroups than active loaders.
    for largest in [true, false] {
        let mut scores = vec![0.0; 16385];
        scores[2047] = if largest { 1.0 } else { -1.0 };
        check_topk(&device, &scores, scores.len(), 769, largest)?;
    }
    // The first split spans more than 32 visits per lane. Concentrate
    // all winners in one lane, then make the fourth candidate win by
    // index alone against later equal scores. Also cover the final tail
    // and a fully masked row.
    let channels = 262_145;
    for largest in [true, false] {
        let sign = if largest { 1.0 } else { -1.0 };
        let mut scores = vec![0.0; channels * 4];
        for i in 0..32 {
            scores[32 * i + 7] = sign * (i + 1) as f32;
        }
        for i in [0, 32, 64, 96] {
            scores[channels + i] = sign;
        }
        scores[channels + 128..channels + 160].fill(sign);
        scores[3 * channels - 1] = sign;
        scores[3 * channels..].fill(-sign * f32::INFINITY);
        for k in [4, 20, 32] {
            check_topk(&device, &scores, channels, k, largest)?;
        }
    }
    Ok(())
}

fn check_topk(
    device: &Device,
    scores: &[f32],
    channels: usize,
    k: usize,
    largest: bool,
) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    let rows = scores.len() / channels;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 23);
    let src_id = graph.create_value(DataType::Float32, static_shape([1, rows, channels]));
    let k_id = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_initializer(
        k_id,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], (k as i64).to_le_bytes().to_vec())
                .into(),
        ),
    );
    let val_id = graph.create_value(DataType::Float32, static_shape([1, rows, k]));
    let idx_id = graph.create_value(DataType::Int64, static_shape([1, rows, k]));
    graph.add_input(src_id);
    graph.add_output(val_id);
    graph.add_output(idx_id);
    let mut topk = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(src_id), Some(k_id)],
        vec![val_id, idx_id],
    );
    topk.attributes.insert("axis".into(), Attribute::Int(-1));
    topk.attributes
        .insert("largest".into(), Attribute::Int(largest.into()));
    topk.attributes.insert("sorted".into(), Attribute::Int(1));
    graph.insert_node(topk);

    let executable = crate::drift::graph::compile(device, &graph)?;
    let mut expected_vals = Vec::new();
    let mut expected_idx = Vec::new();
    for row in scores.chunks_exact(channels) {
        let mut order: Vec<usize> = (0..channels).collect();
        order.sort_by(|&a, &b| {
            let cmp = row[a].total_cmp(&row[b]);
            (if largest { cmp.reverse() } else { cmp }).then_with(|| a.cmp(&b))
        });
        expected_vals.extend(order[..k].iter().map(|&i| row[i]));
        expected_idx.extend(order[..k].iter().map(|&i| i as i64));
    }
    let count = rows * k;
    let bsrc = shared(device, scores)?;
    let mut bval = device.allocate(count * 4, true)?;
    let mut bidx = device.allocate(count * 8, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[bsrc.span(0..scores.len() * 4)?],
        outputs: &[bval.span(0..count * 4)?, bidx.span(0..count * 8)?],
    }])?;
    assert_eq!(
        bval.host_bytes()?,
        expected_vals
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        "rolling TopK values mismatch for channels={channels}, k={k}, largest={largest}"
    );
    let got_idx: Vec<i64> = bidx
        .host_bytes()?
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(
        got_idx, expected_idx,
        "rolling TopK indices mismatch for channels={channels}, k={k}"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_q4k_grouped_prefill_matches_single_token_decode() -> anyhow::Result<()> {
    let _ = metal_device()?;
    check_grouped_prefill(true, 256)?;
    // The down projection needs a second iteration with only half the
    // subgroup reading codes. All lanes must still enter the reduction.
    check_grouped_prefill(true, 768)
}

#[test]
fn grouped_prefill_checks_device_limits_before_binning() -> anyhow::Result<()> {
    check_grouped_prefill(false, 256)
}

fn check_grouped_prefill(run_metal: bool, inter: usize) -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, dequantize_packed::Format,
        quantized_grouped::PACKED_EXPERT_MLP_OP, static_shape,
    };

    let (tokens, groups, selections, k, width) = (40usize, 8usize, 2usize, 256usize, 72usize);

    let make_q4k_bank = |n_experts: usize, rows: usize, cols: usize, seed: usize| {
        let blocks_per_row = cols / 256;
        let mut out = vec![0_u8; n_experts * rows * blocks_per_row * 144];
        for (i, blk) in out.chunks_exact_mut(144).enumerate() {
            let d = 0.05 * (1.0 + ((i + seed) % 5) as f32 * 0.2);
            let dm = 0.025 * (1.0 + ((i + seed) % 3) as f32 * 0.3);
            blk[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            blk[2..4].copy_from_slice(&half::f16::from_f32(dm).to_bits().to_le_bytes());
            for (j, slot) in blk[4..16].iter_mut().enumerate() {
                // Upper bits supply the high two bits of scales and minima
                // for the second half of a block.
                *slot = ((i * 7 + (j + 3) * 5 + seed) % 256) as u8;
            }
            for (j, slot) in blk[16..144].iter_mut().enumerate() {
                *slot = (((i * 11 + (j + 13) * 9 + seed) % 251) & 0xff) as u8;
            }
            // Put opposite nibbles next to all-ones and all-zero bytes.
            // Rotate their positions to expose shifts across byte boundaries.
            let word = [0xf0_u8, 0x0f, 0xff, 0x00];
            let start = 16 + 4 * ((i + seed) % 32);
            blk[start..start + 4].copy_from_slice(&word);
            blk[start..start + 4].rotate_left((i + seed) % 4);
        }
        out
    };
    let p_gate = make_q4k_bank(groups, inter, k, 1);
    let p_up = make_q4k_bank(groups, inter, k, 2);
    let p_down = make_q4k_bank(groups, width, inter, 3);

    let build_graph = |n_tok: usize| {
        let mut g = ir();
        g.set_opset_import(String::new(), 29);
        g.set_opset_import(RUNTIME_DOMAIN, 1);
        let x = g.create_value(DataType::Float32, static_shape([n_tok, k]));
        let w_gate = g.create_value(DataType::Uint8, static_shape([p_gate.len()]));
        let w_up = g.create_value(DataType::Uint8, static_shape([p_up.len()]));
        let w_down = g.create_value(DataType::Uint8, static_shape([p_down.len()]));
        let routes = g.create_value(DataType::Int64, static_shape([n_tok, selections]));
        let coeffs = g.create_value(DataType::Float32, static_shape([n_tok, selections]));
        let y = g.create_value(DataType::Float32, static_shape([n_tok, width]));
        for id in [x, w_gate, routes, w_up, w_down, coeffs] {
            g.add_input(id);
        }
        g.add_output(y);
        let mut mlp = Node::new(
            NodeId(0),
            PACKED_EXPERT_MLP_OP,
            vec![
                Some(x),
                Some(w_gate),
                Some(routes),
                Some(w_up),
                Some(w_down),
                Some(coeffs),
            ],
            vec![y],
        );
        mlp.set_domain(RUNTIME_DOMAIN);
        mlp.version = Some(1);
        mlp.attributes.insert(
            "format".into(),
            Attribute::String(Format::Q4K.name().into()),
        );
        mlp.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![groups as i64, inter as i64, k as i64]),
        );
        mlp.attributes.insert(
            "up_format".into(),
            Attribute::String(Format::Q4K.name().into()),
        );
        mlp.attributes.insert(
            "down_format".into(),
            Attribute::String(Format::Q4K.name().into()),
        );
        mlp.attributes.insert(
            "down_shape".into(),
            Attribute::Ints(vec![groups as i64, width as i64, inter as i64]),
        );
        mlp.attributes.insert(
            "mixture_selections".into(),
            Attribute::Int(selections as i64),
        );
        mlp.attributes.insert(
            nxrt_ir::quantized_grouped::SKIP_MINUS_ONE.into(),
            Attribute::Int(1),
        );
        g.insert_node(mlp);
        g
    };

    if !run_metal {
        fn ports<const X: u32, const BYTES: u32>(
            graph: &nxrt_ir::Graph,
        ) -> anyhow::Result<Vec<(usize, usize)>> {
            super::super::record_shader_ports_with_limits::<X, BYTES>(|api| {
                crate::drift::graph::prepare(api, graph)?;
                Ok(())
            })
        }
        let routed = [(1, 2), (1, 1), (4, 1), (4, 1)];
        let binned = [(1, 2), (1, 1), (1, 2), (5, 1), (4, 1), (3, 1)];
        let g = build_graph(16);
        assert_eq!(ports::<256, 14080>(&g)?, binned);
        assert_eq!(ports::<256, 14079>(&g)?, routed);
        assert_eq!(ports::<255, 32768>(&g)?, routed);
        assert_eq!(ports::<32, 0>(&g)?, routed);
        assert_eq!(ports::<256, 14080>(&build_graph(15))?, routed);
        return Ok(());
    }

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel_batched =
        crate::drift::graph::prepare(backend.primitive_api.clone(), &build_graph(tokens))?;
    let limited = |bytes| {
        let mut api = backend.primitive_api.clone();
        api.test_workgroup_limit = bytes;
        crate::drift::graph::prepare(api, &build_graph(tokens))
    };
    // Exercise both sides of the one-float4 exchange requirement while
    // keeping the binned GEMM and parallel down mixture disabled.
    let routed = limited(14079)?;
    let split = limited(16)?;
    let combined = limited(15)?;
    let serial = limited(0)?;
    let kernel_single =
        crate::drift::graph::prepare(backend.primitive_api.clone(), &build_graph(1))?;

    let vx: Vec<f32> = (0..tokens * k)
        .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.05)
        .collect();
    // Route tokens with intentional hot experts (>32 hits on expert 0 -> multi-tile!)
    // and empty experts (0 hits on expert 7).
    let mut vroutes = Vec::with_capacity(tokens * selections);
    let mut vcoeffs = Vec::with_capacity(tokens * selections);
    for t in 0..tokens {
        let e0 = if t < 35 { 0i64 } else { ((t % 6) + 1) as i64 };
        let e1 = ((t % 6) + 1) as i64;
        vroutes.push(e0);
        vroutes.push(e1);
        let c0 = 0.6 + (t % 5) as f32 * 0.05;
        vcoeffs.push(c0);
        vcoeffs.push(1.0 - c0);
    }

    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::DeviceId;
    let cpu = DeviceId::cpu();
    let s_pg = [p_gate.len()];
    let s_pu = [p_up.len()];
    let s_pd = [p_down.len()];
    let batch =
        |kernel: &dyn nxrt_ep_api::Kernel, vroutes: &[i64], vcoeffs: &[f32]| -> anyhow::Result<_> {
            let mut actual = vec![0.0_f32; tokens * width];
            kernel.execute(
                &[
                    TensorView::new(
                        DevicePtr(vx.as_ptr().cast()),
                        DataType::Float32,
                        &[tokens, k],
                        &[k as i64, 1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(p_gate.as_ptr().cast()),
                        DataType::Uint8,
                        &s_pg,
                        &[1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(vroutes.as_ptr().cast()),
                        DataType::Int64,
                        &[tokens, selections],
                        &[selections as i64, 1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(p_up.as_ptr().cast()),
                        DataType::Uint8,
                        &s_pu,
                        &[1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(p_down.as_ptr().cast()),
                        DataType::Uint8,
                        &s_pd,
                        &[1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(vcoeffs.as_ptr().cast()),
                        DataType::Float32,
                        &[tokens, selections],
                        &[selections as i64, 1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(actual.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[tokens, width],
                    &[width as i64, 1],
                    cpu,
                )],
            )?;

            Ok(actual)
        };
    let run = |vroutes: &[i64], vcoeffs: &[f32]| -> anyhow::Result<_> {
        let actual = batch(kernel_batched.as_ref(), vroutes, vcoeffs)?;
        // Compare every token against single-token decode path.
        let mut expected = vec![0.0_f32; tokens * width];
        for t in 0..tokens {
            kernel_single.execute(
                &[
                    TensorView::new(
                        DevicePtr(vx[t * k..].as_ptr().cast()),
                        DataType::Float32,
                        &[1, k],
                        &[k as i64, 1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(p_gate.as_ptr().cast()),
                        DataType::Uint8,
                        &s_pg,
                        &[1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(vroutes[t * selections..].as_ptr().cast()),
                        DataType::Int64,
                        &[1, selections],
                        &[selections as i64, 1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(p_up.as_ptr().cast()),
                        DataType::Uint8,
                        &s_pu,
                        &[1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(p_down.as_ptr().cast()),
                        DataType::Uint8,
                        &s_pd,
                        &[1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(vcoeffs[t * selections..].as_ptr().cast()),
                        DataType::Float32,
                        &[1, selections],
                        &[selections as i64, 1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(expected[t * width..].as_mut_ptr().cast()),
                    DataType::Float32,
                    &[1, width],
                    &[width as i64, 1],
                    cpu,
                )],
            )?;
        }
        Ok((actual, expected))
    };
    let (actual, expected) = run(&vroutes, &vcoeffs)?;
    // Compare each reduction order against itself, with the same expert
    // contributing zero by coefficient instead of by a skipped route.
    let mut skipped = vroutes.clone();
    let mut masked = vcoeffs.clone();
    for t in (0..tokens).step_by(3) {
        skipped[t * selections + 1] = -1;
        masked[t * selections + 1] = 0.;
    }
    skipped[0] = -1;
    masked[0] = 0.;
    let (prefill, decode) = run(&skipped, &vcoeffs)?;
    let (masked_prefill, masked_decode) = run(&vroutes, &masked)?;
    assert!(prefill[..width].iter().all(|&v| v == 0.0));
    assert_eq!(prefill, masked_prefill);
    assert_eq!(decode, masked_decode);
    // Independent scalar Q4_K reference. Unpack each 256-value block in
    // logical column order before doing any products or reductions.
    let unpack = |bank: &[u8]| {
        bank.chunks_exact(144)
            .flat_map(|block| {
                let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f64();
                let min = half::f16::from_le_bytes([block[2], block[3]]).to_f64();
                let s = &block[4..16];
                (0..256).map(move |i| {
                    let j = i / 32;
                    let (a, b) = if j < 4 {
                        (s[j] & 63, s[j + 4] & 63)
                    } else {
                        (
                            (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4),
                            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
                        )
                    };
                    let code = (block[16 + i / 64 * 32 + i % 32] >> (4 * (j % 2))) & 15;
                    scale * f64::from(a) * f64::from(code) - min * f64::from(b)
                })
            })
            .collect::<Vec<_>>()
    };
    let gate = unpack(&p_gate);
    let up = unpack(&p_up);
    let down = unpack(&p_down);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    for (case, ids, batched, single) in [
        ("ordinary", &vroutes, actual, expected),
        ("skipped", &skipped, prefill, decode),
    ] {
        let mut reference = vec![0.; tokens * width];
        for (slot, &expert) in ids.iter().enumerate() {
            if expert == -1 {
                continue;
            }
            let t = slot / selections;
            let x = vx[t * k..(t + 1) * k]
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<_>>();
            let hidden = (0..inter)
                .map(|j| {
                    let start = (expert as usize * inter + j) * k;
                    let g = dot(&gate[start..start + k], &x);
                    let u = dot(&up[start..start + k], &x);
                    g / (1. + (-g).exp()) * u
                })
                .collect::<Vec<_>>();
            for j in 0..width {
                let start = (expert as usize * width + j) * inter;
                reference[t * width + j] +=
                    f64::from(vcoeffs[slot]) * dot(&down[start..start + inter], &hidden);
            }
        }
        let check = |name: &str, values: &[f32], target: &[f64]| {
            assert_eq!(values.len(), tokens * width);
            assert_eq!(values.len(), target.len());
            let mut worst = (0., 0, 0., 0.);
            for (i, (&a, &b)) in values.iter().zip(target).enumerate() {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{case} {name} nonfinite at {i}: {a} vs {b}"
                );
                let rel = (f64::from(a) - b).abs() / (1. + b.abs());
                if rel > worst.0 {
                    worst = (rel, i, a, b);
                }
            }
            let (error, i, a, b) = worst;
            let t = i / width;
            eprintln!("Q4_K {case} {name} max normalized error {error}");
            assert!(
                error < 1e-5,
                "Q4_K {case} {name} error {error} at token {t}, column {}: {a} vs {b}, routes {:?}",
                i % width,
                &ids[t * selections..(t + 1) * selections]
            );
        };
        check(
            "prefill vs decode",
            &batched,
            &single.iter().copied().map(f64::from).collect::<Vec<_>>(),
        );
        check("prefill vs FP64", &batched, &reference);
        for (label, kernel) in [
            ("routed vs FP64", &routed),
            ("split banks vs FP64", &split),
            ("combined banks vs FP64", &combined),
            ("serial vs FP64", &serial),
        ] {
            let result = batch(kernel.as_ref(), ids, &vcoeffs)?;
            check(label, &result, &reference);
            if ids == &skipped {
                assert_eq!(result, batch(kernel.as_ref(), &vroutes, &masked)?);
            }
        }
        check("decode vs FP64", &single, &reference);
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_flash_prefill_attention_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let (heads, kv_heads, queries, keys, dim) = (4usize, 2usize, 18usize, 64usize, 128usize);
    let scale = 1.0f32 / (dim as f32).sqrt();

    let mut graph = ir();
    graph.set_opset_import(String::new(), 23);
    let q_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, dim]));
    let k_id = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, dim]));
    let v_id = graph.create_value(DataType::Float32, static_shape([1, kv_heads, keys, dim]));
    let m_f32_id = graph.create_value(DataType::Float32, static_shape([1, 1, queries, keys]));
    let zero_id = graph.create_value(DataType::Float32, static_shape([1]));
    graph.set_initializer(
        zero_id,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![1], 0.0f32.to_le_bytes().to_vec()).into(),
        ),
    );
    let m_bool_id = graph.create_value(DataType::Bool, static_shape([1, 1, queries, keys]));
    let out_id = graph.create_value(DataType::Float32, static_shape([1, heads, queries, dim]));
    for id in [q_id, k_id, v_id, m_f32_id] {
        graph.add_input(id);
    }
    graph.add_output(out_id);
    graph.insert_node(Node::new(
        NodeId(0),
        "Greater",
        vec![Some(m_f32_id), Some(zero_id)],
        vec![m_bool_id],
    ));
    let mut attn = Node::new(
        NodeId(1),
        "Attention",
        vec![Some(q_id), Some(k_id), Some(v_id), Some(m_bool_id)],
        vec![out_id],
    );
    attn.attributes
        .insert("scale".into(), Attribute::Float(scale));
    graph.insert_node(attn);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let vq: Vec<f32> = (0..heads * queries * dim)
        .map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.06)
        .collect();
    let vk: Vec<f32> = (0..kv_heads * keys * dim)
        .map(|i| (((i * 23 + 7) % 17) as f32 - 8.0) * 0.06)
        .collect();
    let vv: Vec<f32> = (0..kv_heads * keys * dim)
        .map(|i| (((i * 29 + 11) % 21) as f32 - 10.0) * 0.05)
        .collect();
    // Causal + sparse holes + one fully-masked query row (q=0 has 0 valid keys -> 0 output).
    let mut mask_f32 = vec![0.0f32; queries * keys];
    for q in 1..queries {
        for t in 0..keys {
            if t <= q * 3 && (t % 5 != 3) {
                mask_f32[q * keys + t] = 1.0;
            }
        }
    }

    let mut expected = vec![0.0f32; heads * queries * dim];
    for h in 0..heads {
        let kh = (h * kv_heads) / heads;
        for q in 0..queries {
            let mut max_s = f32::NEG_INFINITY;
            let mut scores = vec![f32::NEG_INFINITY; keys];
            for t in 0..keys {
                if mask_f32[q * keys + t] == 0.0 {
                    continue;
                }
                let q_row = &vq[(h * queries + q) * dim..][..dim];
                let k_row = &vk[(kh * keys + t) * dim..][..dim];
                let s: f32 = q_row.iter().zip(k_row).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f32;
            let mut probs = vec![0.0f32; keys];
            for t in 0..keys {
                if mask_f32[q * keys + t] != 0.0 {
                    let p = (scores[t] - max_s).exp();
                    probs[t] = p;
                    denom += p;
                }
            }
            if denom > 0.0 {
                for d in 0..dim {
                    let mut acc = 0.0f32;
                    for t in 0..keys {
                        if probs[t] != 0.0 {
                            acc += (probs[t] / denom) * vv[(kh * keys + t) * dim + d];
                        }
                    }
                    expected[(h * queries + q) * dim + d] = acc;
                }
            }
        }
    }

    let bq = shared(&device, &vq)?;
    let bk = shared(&device, &vk)?;
    let bv = shared(&device, &vv)?;
    let bm = shared(&device, &mask_f32)?;
    let mut bo = device.allocate(expected.len() * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            bq.span(0..vq.len() * 4)?,
            bk.span(0..vk.len() * 4)?,
            bv.span(0..vv.len() * 4)?,
            bm.span(0..mask_f32.len() * 4)?,
        ],
        outputs: &[bo.span(0..expected.len() * 4)?],
    }])?;
    assert!(
        max_abs_difference(bo.host_bytes()?, &expected) < 1e-4,
        "FlashAttention prefill output mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_sample_logits_greedy_and_topk_topp_matches_cpu() -> anyhow::Result<()> {
    use nxrt_ir::{
        DataType, Node, NodeId, RUNTIME_DOMAIN,
        sample_logits::{self, PARAMS_LEN, RESULT_LEN},
        static_shape,
    };

    let device = metal_device()?;
    let vocab = 248_320usize; // Exact Qwen4-35B-A3B vocab size!

    let mut graph = ir();
    graph.set_opset_import(RUNTIME_DOMAIN, 1);
    let l_id = graph.create_value(DataType::Float32, static_shape([1, vocab]));
    let p_id = graph.create_value(DataType::Float32, static_shape([PARAMS_LEN]));
    let r_id = graph.create_value(DataType::Int32, static_shape([RESULT_LEN]));
    graph.add_input(l_id);
    graph.add_input(p_id);
    graph.add_output(r_id);
    let mut n = Node::new(
        NodeId(0),
        sample_logits::OP,
        vec![Some(l_id), Some(p_id)],
        vec![r_id],
    );
    n.set_domain(RUNTIME_DOMAIN);
    n.version = Some(1);
    graph.insert_node(n);

    let executable =
        crate::drift::graph::replay_runtime(graph, |g| crate::drift::graph::compile(&device, g))?;

    // Build realistic 248K logits with a sharp top cluster + an exact tie for greedy.
    let mut logits: Vec<f32> = (0..vocab)
        .map(|i| (((i * 37 + 13) % 1009) as f32) * 0.01 - 5.0)
        .collect();
    // Plant exact peak tie at 12_345 and 199_999 (smallest index 12_345 must win!).
    logits[12_345] = 18.5;
    logits[199_999] = 18.5;
    logits[50_000] = 18.1;
    logits[77_777] = 17.8;
    logits[240_000] = 17.4;

    let bl = shared(&device, &logits)?;
    let mut bp = device.allocate(PARAMS_LEN * 4, true)?;
    let mut br = device.allocate(RESULT_LEN * 4, true)?;

    let mut run = |params: [f32; PARAMS_LEN]| -> anyhow::Result<(i32, i32)> {
        bp.host_bytes()?.copy_from_slice(
            &params
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[bl.span(0..logits.len() * 4)?, bp.span(0..PARAMS_LEN * 4)?],
            outputs: &[br.span(0..RESULT_LEN * 4)?],
        }])?;
        let out = br.host_bytes()?;
        let tok = i32::from_le_bytes(out[0..4].try_into().unwrap());
        let nf = i32::from_le_bytes(out[4..8].try_into().unwrap());
        Ok((tok, nf))
    };

    // 1. Greedy argmax + tie-break (lowest index 12_345 wins).
    let (tok, nf) = run(sample_logits::encode_params(
        0.0, 0, 1.0, 0.0, true, 0.5, false,
    ))?;
    assert_eq!((tok, nf), (12_345, 0), "greedy argmax mismatch");

    // 2. Stochastic Temperature=0.7, TopK=40, TopP=0.95, MinP=0.05 across multiple RNG values
    //    for both TemperatureFirst and llama.cpp default (TemperatureLast) orders.
    let (temp, top_k, top_p, min_p) = (0.7_f32, 40usize, 0.95_f32, 0.05_f32);
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    for temp_last in [false, true] {
        let top: Vec<(usize, f32)> = order[..top_k]
            .iter()
            .map(|&i| {
                (
                    i,
                    if temp_last {
                        logits[i]
                    } else {
                        logits[i] / temp
                    },
                )
            })
            .collect();
        let max_v = top[0].1;
        let w: Vec<f32> = top.iter().map(|&(_, v)| (v - max_v).exp()).collect();
        let sum_w: f32 = w.iter().sum();
        let mut p_count = top.len();
        let mut cum = 0.0_f32;
        for (i, &wi) in w.iter().enumerate() {
            cum += wi / sum_w;
            if cum >= top_p {
                p_count = i + 1;
                break;
            }
        }
        let p_sum: f32 = w[..p_count].iter().sum();
        let min_p_thresh = min_p.min(1.0) * (w[0] / p_sum);
        let mut surv: Vec<(usize, f32, f32)> = top[..p_count]
            .iter()
            .zip(&w[..p_count])
            .enumerate()
            .filter(|&(i, (_, &wi))| (wi / p_sum) >= min_p_thresh || i == 0)
            .map(|(_, (&(id, v), &wi))| (id, v, wi))
            .collect();
        if temp_last {
            let max_s = surv[0].1 / temp;
            for item in &mut surv {
                item.2 = (item.1 / temp - max_s).exp();
            }
        }
        surv.sort_by_key(|&(id, _, _)| id);
        let final_sum: f32 = surv.iter().map(|&(_, _, wi)| wi).sum();

        for rng in [0.0_f32, 0.15, 0.45, 0.72, 0.99] {
            let mut c = 0.0_f32;
            let mut expected_tok = surv.last().unwrap().0 as i32;
            for &(id, _, wi) in &surv {
                c += wi / final_sum;
                if rng < c {
                    expected_tok = id as i32;
                    break;
                }
            }
            let (got_tok, got_nf) = run(sample_logits::encode_params(
                temp, top_k, top_p, min_p, false, rng, temp_last,
            ))?;
            assert_eq!(
                (got_tok, got_nf),
                (expected_tok, 0),
                "stochastic SampleLogits mismatch at temp_last={temp_last} rng={rng}"
            );
        }
    }

    // 3. Non-finite detection.
    drop(run);
    logits[123_456] = f32::NAN;
    let bl_nan = shared(&device, &logits)?;
    bp.host_bytes()?.copy_from_slice(
        &sample_logits::encode_params(0.7, 40, 0.95, 0.05, false, 0.5, true)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            bl_nan.span(0..logits.len() * 4)?,
            bp.span(0..PARAMS_LEN * 4)?,
        ],
        outputs: &[br.span(0..RESULT_LEN * 4)?],
    }])?;
    let nf_nan = i32::from_le_bytes(br.host_bytes()?[4..8].try_into().unwrap());
    assert_eq!(nf_nan, 1, "NaN logit must set non_finite flag");
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_scatter_shared_1d_inverse_map_matches_reference() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, static_shape};

    let device = metal_device()?;
    let (heads, extent, length, width) = (2usize, 32usize, 12usize, 16usize);
    let shape_data = [1, heads, extent, width];
    let shape_upd = [1, heads, length, width];
    let shape_idx_1d = [1, 1, length, 1];

    // Cover both reduction="none" (overwrite with negative & duplicate indices: last writer wins)
    // and reduction="add" (duplicate indices sum in order, unique hits use O(1) path).
    let indices_ok: Vec<i64> = vec![0, 5, -1, 5, 12, 0, 31, 7, 5, 19, 12, 2];
    let indices_oob: Vec<i64> = vec![0, 5, 32, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    let data_f32: Vec<f32> = (0..heads * extent * width)
        .map(|i| ((i * 7 + 3) % 29) as f32 * 0.25 - 2.0)
        .collect();
    let upd_f32: Vec<f32> = (0..heads * length * width)
        .map(|i| ((i * 11 + 5) % 19) as f32 * 0.5 - 3.0)
        .collect();

    for (reduction, is_add) in [("none", false), ("add", true)] {
        let mut graph = ir();
        let d_id = graph.create_value(DataType::Float32, static_shape(shape_data));
        let i_id = graph.create_value(DataType::Int64, static_shape(shape_idx_1d));
        let u_id = graph.create_value(DataType::Float32, static_shape(shape_upd));
        let exp_shape_id = graph.create_value(DataType::Int64, static_shape([4]));
        graph.set_initializer(
            exp_shape_id,
            nxrt_ir::WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Int64,
                    vec![4],
                    [1i64, heads as i64, length as i64, width as i64]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                )
                .into(),
            ),
        );
        let i_exp = graph.create_value(DataType::Int64, static_shape(shape_upd));
        let out_id = graph.create_value(DataType::Float32, static_shape(shape_data));
        graph.add_input(d_id);
        graph.add_input(i_id);
        graph.add_input(u_id);
        graph.add_output(out_id);
        graph.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(i_id), Some(exp_shape_id)],
            vec![i_exp],
        ));
        let mut scatter = Node::new(
            NodeId(1),
            "ScatterElements",
            vec![Some(d_id), Some(i_exp), Some(u_id)],
            vec![out_id],
        );
        scatter.attributes.insert("axis".into(), Attribute::Int(2));
        scatter.attributes.insert(
            "reduction".into(),
            Attribute::String(reduction.as_bytes().to_vec()),
        );
        graph.insert_node(scatter);

        let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;

        use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use nxrt_ir::DeviceId;
        let cpu = DeviceId::cpu();
        let stride_d = [
            (heads * extent * width) as i64,
            (extent * width) as i64,
            width as i64,
            1,
        ];
        let stride_u = [
            (heads * length * width) as i64,
            (length * width) as i64,
            width as i64,
            1,
        ];
        let stride_i = [length as i64, length as i64, 1, 1];
        let mut actual = vec![0.0_f32; data_f32.len()];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(data_f32.as_ptr().cast()),
                    DataType::Float32,
                    &shape_data,
                    &stride_d,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(indices_ok.as_ptr().cast()),
                    DataType::Int64,
                    &shape_idx_1d,
                    &stride_i,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(upd_f32.as_ptr().cast()),
                    DataType::Float32,
                    &shape_upd,
                    &stride_u,
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &shape_data,
                &stride_d,
                cpu,
            )],
        )?;

        let mut expected = data_f32.clone();
        for h in 0..heads {
            for (i, &raw) in indices_ok.iter().enumerate() {
                let dst = if raw < 0 {
                    (raw + extent as i64) as usize
                } else {
                    raw as usize
                };
                for c in 0..width {
                    let doff = (h * extent + dst) * width + c;
                    let uoff = (h * length + i) * width + c;
                    if is_add {
                        expected[doff] += upd_f32[uoff];
                    } else {
                        expected[doff] = upd_f32[uoff];
                    }
                }
            }
        }
        let max_diff = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "O(1) shared-1D ScatterElements ({reduction}) max_diff={max_diff}"
        );

        // Out-of-bounds index must fail execution.
        let oob = kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(data_f32.as_ptr().cast()),
                    DataType::Float32,
                    &shape_data,
                    &stride_d,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(indices_oob.as_ptr().cast()),
                    DataType::Int64,
                    &shape_idx_1d,
                    &stride_i,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(upd_f32.as_ptr().cast()),
                    DataType::Float32,
                    &shape_upd,
                    &stride_u,
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &shape_data,
                &stride_d,
                cpu,
            )],
        );
        assert!(oob.is_err(), "out-of-bounds index must fail ({reduction})");
    }
    let _ = device;
    Ok(())
}
