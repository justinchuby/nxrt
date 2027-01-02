use super::*;

pub(in crate::drift) fn permuted_rms_graph(
    rows: usize,
    flatten: bool,
    slice: bool,
    prefix: usize,
    eps: f32,
) -> nxrt_ir::Graph {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, WeightRef, static_shape};
    let (groups, channels, width) = (2usize, 3usize, 8usize);
    let heads = groups * channels;
    let total = heads * width;
    let full = prefix + total;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_value(DataType::Float32, static_shape([1, rows, heads, width]));
    let scale = graph.create_value(DataType::Float32, static_shape([width]));
    let packed = graph.create_value(DataType::Float32, static_shape([1, rows, full]));

    let c_i64 = |g: &mut nxrt_ir::Graph, vals: &[i64]| {
        let id = g.create_value(DataType::Int64, static_shape([vals.len()]));
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![vals.len()],
                bytes,
            ))),
        );
        id
    };
    let s_start = c_i64(&mut graph, &[prefix as i64]);
    let s_end = c_i64(&mut graph, &[full as i64]);
    let s_axis = c_i64(&mut graph, &[-1]);
    let sh_5d = c_i64(
        &mut graph,
        &[1, rows as i64, groups as i64, channels as i64, width as i64],
    );
    let sh_flat = c_i64(&mut graph, &[1, rows as i64, total as i64]);
    let sh_4d = c_i64(&mut graph, &[1, rows as i64, heads as i64, width as i64]);

    let sliced = graph.create_value(DataType::Float32, static_shape([1, rows, total]));
    let v5d = graph.create_value(
        DataType::Float32,
        static_shape([1, rows, groups, channels, width]),
    );
    let tr = graph.create_value(
        DataType::Float32,
        static_shape([1, rows, channels, groups, width]),
    );
    let flat = graph.create_value(DataType::Float32, static_shape([1, rows, total]));
    let v4d = graph.create_value(DataType::Float32, static_shape([1, rows, heads, width]));
    let sig = graph.create_value(DataType::Float32, static_shape([1, rows, heads, width]));
    let rms = graph.create_value(DataType::Float32, static_shape([1, rows, heads, width]));
    let out = graph.create_value(DataType::Float32, static_shape([1, rows, heads, width]));
    graph.add_output(out);

    graph.add_input(x);
    graph.add_input(scale);
    if slice {
        graph.add_input(packed);
        graph.insert_node(Node::new(
            NodeId(0),
            "Slice",
            vec![Some(packed), Some(s_start), Some(s_end), Some(s_axis)],
            vec![sliced],
        ));
        graph.insert_node(Node::new(
            NodeId(1),
            "Reshape",
            vec![Some(sliced), Some(sh_5d)],
            vec![v5d],
        ));
    } else {
        graph.add_input(v5d);
    }
    let mut tnode = Node::new(NodeId(2), "Transpose", vec![Some(v5d)], vec![tr]);
    tnode
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2, 4]));
    graph.insert_node(tnode);
    let gate_input = if flatten {
        graph.insert_node(Node::new(
            NodeId(3),
            "Reshape",
            vec![Some(tr), Some(sh_flat)],
            vec![flat],
        ));
        flat
    } else {
        tr
    };
    graph.insert_node(Node::new(
        NodeId(4),
        "Reshape",
        vec![Some(gate_input), Some(sh_4d)],
        vec![v4d],
    ));
    graph.insert_node(Node::new(NodeId(5), "Sigmoid", vec![Some(v4d)], vec![sig]));
    let mut rnode = Node::new(
        NodeId(6),
        "RMSNormalization",
        vec![Some(x), Some(scale)],
        vec![rms],
    );
    rnode.attributes.insert("axis".into(), Attribute::Int(-1));
    rnode
        .attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    graph.insert_node(rnode);
    graph.insert_node(Node::new(
        NodeId(7),
        "Mul",
        vec![Some(rms), Some(sig)],
        vec![out],
    ));

    graph
}

#[test]
fn grouped_gate_preserves_token_rows() -> anyhow::Result<()> {
    for rows in [2, 3, 4] {
        let graph = permuted_rms_graph(rows, false, false, 0, 0.03125);
        super::super::assert_single_shader(&graph)?;
    }
    Ok(())
}

pub(super) fn check_sliced_permuted_gated_rms(
    flatten: bool,
    device: Option<Device>,
) -> anyhow::Result<()> {
    let groups = 2usize;
    let channels = 3usize;
    let heads = groups * channels;
    let width = 8usize;
    let total = heads * width;
    let prefix = 16usize;
    let full = prefix + total;
    let eps = 0.03125_f32;

    let graph = permuted_rms_graph(1, flatten, true, prefix, eps);
    let Some(device) = device else {
        return super::super::assert_single_shader(&graph);
    };
    #[cfg(feature = "fusion-ablation")]
    let device = observe_fusions(&device)?;
    let executable = crate::drift::graph::compile(&device, &graph)?;
    #[cfg(feature = "fusion-ablation")]
    {
        use crate::fusion::Rules;
        let report = device.api().ablation.snapshot();
        let gate = &report[&Rules::DriftPermutedGate];
        // The gate is a candidate, but the RMS upgrade owns the only shader.
        assert_eq!((gate.proposals, gate.changed), (1, 0));
        assert_eq!(report[&Rules::DriftGatedRms].changed, 1);
    }
    let x_vals: Vec<f32> = (0..total)
        .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.1)
        .collect();
    let sc_vals: Vec<f32> = (0..width).map(|i| 0.5 + i as f32 * 0.1).collect();
    let packed_vals: Vec<f32> = (0..full)
        .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.15)
        .collect();
    let x_buf = shared(&device, &x_vals)?;
    let sc_buf = shared(&device, &sc_vals)?;
    let pk_buf = shared(&device, &packed_vals)?;
    let mut out_buf = device.allocate(total * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            x_buf.span(0..total * 4)?,
            sc_buf.span(0..width * 4)?,
            pk_buf.span(0..full * 4)?,
        ],
        outputs: &[out_buf.span(0..total * 4)?],
    }])?;

    let mut expected = vec![0.0f32; total];
    for h in 0..heads {
        let row = &x_vals[h * width..(h + 1) * width];
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / width as f32;
        let denom = (mean_sq + eps).sqrt();
        let src_h = (h % groups) * channels + (h / groups);
        for c in 0..width {
            let g = packed_vals[prefix + src_h * width + c];
            let s = 1.0 / (1.0 + (-g).exp());
            expected[h * width + c] = (row[c] / denom) * sc_vals[c] * s;
        }
    }
    assert!(
        max_abs_difference(out_buf.host_bytes()?, &expected) < 1e-5,
        "sliced permuted GatedRms mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_conv_la_gated_rms() -> anyhow::Result<()> {
    check_conv_la_gated_rms(false, Some(metal_device()?))?;
    check_conv_la_gated_rms(true, Some(metal_device()?))
}

#[test]
fn conv_la_gated_rms_fuses_folded_head_view() -> anyhow::Result<()> {
    check_conv_la_gated_rms(false, None)?;
    check_conv_la_gated_rms(true, None)
}

fn check_conv_la_gated_rms(permuted: bool, device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, WeightRef, static_shape};

    let qh = 2usize;
    let kh = 2usize;
    let sh = 4usize;
    let dk = 128usize;
    let dv = 128usize;
    let taps = 4usize;
    let history = 3usize;
    let q_ch = qh * dk;
    let k_ch = kh * dk;
    let v_ch = sh * dv;
    let total_ch = q_ch + k_ch + v_ch;
    let q_eps = 1e-6_f32;
    let k_eps = 1e-6_f32;
    let rms_eps = 1e-5_f32;
    let scale_val = 1.0_f32 / (dk as f32).sqrt();

    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import("com.microsoft", 1);
    let c_i64 = |g: &mut nxrt_ir::Graph, vals: &[i64]| {
        let id = g.create_value(DataType::Int64, static_shape([vals.len()]));
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![vals.len()],
                bytes,
            ))),
        );
        id
    };
    let c_f32 = |g: &mut nxrt_ir::Graph, val: f32| {
        let id = g.create_value(DataType::Float32, static_shape([1]));
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![1],
                val.to_le_bytes().to_vec(),
            ))),
        );
        id
    };

    let input_channels = if permuted { total_ch + 16 } else { total_ch };
    let conv_input = g.create_value(
        DataType::Float32,
        if permuted {
            static_shape([1, 1, input_channels])
        } else {
            static_shape([1, total_ch, 1])
        },
    );
    let conv_w = g.create_value(DataType::Float32, static_shape([total_ch, 1, taps]));
    let conv_past = g.create_value(DataType::Float32, static_shape([1, total_ch, history]));
    let la_past = g.create_value(DataType::Float32, static_shape([1, sh, dk, dv]));
    let decay = g.create_value(DataType::Float32, static_shape([1, 1, sh]));
    let beta = g.create_value(DataType::Float32, static_shape([1, 1, sh]));
    let rms_scale = g.create_value(DataType::Float32, static_shape([dv]));
    let gate_shape = if permuted {
        static_shape([1, 1, 2, 2, dv])
    } else {
        static_shape([1, 1, sh, dv])
    };
    let gate = g.create_value(DataType::Float32, gate_shape);
    for id in [
        conv_input, conv_w, conv_past, la_past, decay, beta, rms_scale, gate,
    ] {
        g.add_input(id);
    }

    let conv_x = if permuted {
        let start = c_i64(&mut g, &[0]);
        let end = c_i64(&mut g, &[total_ch as i64]);
        let axis = c_i64(&mut g, &[-1]);
        let prefix = g.create_value(DataType::Float32, static_shape([1, 1, total_ch]));
        g.insert_node(Node::new(
            NodeId(0),
            "Slice",
            vec![Some(conv_input), Some(start), Some(end), Some(axis)],
            vec![prefix],
        ));
        let x = g.create_value(DataType::Float32, static_shape([1, total_ch, 1]));
        let mut tp = Node::new(NodeId(0), "Transpose", vec![Some(prefix)], vec![x]);
        tp.attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
        g.insert_node(tp);
        x
    } else {
        conv_input
    };
    let conv_y = g.create_value(DataType::Float32, static_shape([1, total_ch, 1]));
    let conv_present = g.create_value(DataType::Float32, static_shape([1, total_ch, history]));
    let conv_tp = g.create_value(DataType::Float32, static_shape([1, 1, total_ch]));
    let q_sl = g.create_value(DataType::Float32, static_shape([1, 1, q_ch]));
    let k_sl = g.create_value(DataType::Float32, static_shape([1, 1, k_ch]));
    let v_sl = g.create_value(DataType::Float32, static_shape([1, 1, v_ch]));
    let q_4d = g.create_value(DataType::Float32, static_shape([1, 1, qh, dk]));
    let k_4d = g.create_value(DataType::Float32, static_shape([1, 1, kh, dk]));

    let mut conv = Node::new(
        NodeId(0),
        "CausalConvWithState",
        vec![Some(conv_x), Some(conv_w), None, Some(conv_past)],
        vec![conv_y, conv_present],
    );
    conv.attributes
        .insert("activation".into(), Attribute::String("silu".into()));
    g.insert_node(conv);
    let mut tp = Node::new(NodeId(1), "Transpose", vec![Some(conv_y)], vec![conv_tp]);
    tp.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    g.insert_node(tp);

    let ax_m1 = c_i64(&mut g, &[-1]);
    let s0_a = c_i64(&mut g, &[0]);
    let s0_b = c_i64(&mut g, &[q_ch as i64]);
    let s1_b = c_i64(&mut g, &[(q_ch + k_ch) as i64]);
    let s2_b = c_i64(&mut g, &[total_ch as i64]);
    g.insert_node(Node::new(
        NodeId(2),
        "Slice",
        vec![Some(conv_tp), Some(s0_a), Some(s0_b), Some(ax_m1)],
        vec![q_sl],
    ));
    g.insert_node(Node::new(
        NodeId(3),
        "Slice",
        vec![Some(conv_tp), Some(s0_b), Some(s1_b), Some(ax_m1)],
        vec![k_sl],
    ));
    g.insert_node(Node::new(
        NodeId(4),
        "Slice",
        vec![Some(conv_tp), Some(s1_b), Some(s2_b), Some(ax_m1)],
        vec![v_sl],
    ));

    let sh_q4 = c_i64(&mut g, &[1, 1, qh as i64, dk as i64]);
    let sh_k4 = c_i64(&mut g, &[1, 1, kh as i64, dk as i64]);
    g.insert_node(Node::new(
        NodeId(5),
        "Reshape",
        vec![Some(q_sl), Some(sh_q4)],
        vec![q_4d],
    ));
    g.insert_node(Node::new(
        NodeId(6),
        "Reshape",
        vec![Some(k_sl), Some(sh_k4)],
        vec![k_4d],
    ));

    // L2 normalization on Q and K + reshape back to 3D for LinearAttention.
    let mut next_id = 7u32;
    let mut add_l2 = |src: nxrt_ir::ValueId, heads: usize, eps: f32| -> nxrt_ir::ValueId {
        let sq = g.create_value(DataType::Float32, static_shape([1, 1, heads, dk]));
        let red = g.create_value(DataType::Float32, static_shape([1, 1, heads, 1]));
        let shft = g.create_value(DataType::Float32, static_shape([1, 1, heads, 1]));
        let rt = g.create_value(DataType::Float32, static_shape([1, 1, heads, 1]));
        let div = g.create_value(DataType::Float32, static_shape([1, 1, heads, dk]));
        let flat = g.create_value(DataType::Float32, static_shape([1, 1, heads * dk]));
        let eps_v = c_f32(&mut g, eps);
        let sh_3 = c_i64(&mut g, &[1, 1, (heads * dk) as i64]);
        g.insert_node(Node::new(
            NodeId(next_id),
            "Mul",
            vec![Some(src), Some(src)],
            vec![sq],
        ));
        next_id += 1;
        let mut r = Node::new(
            NodeId(next_id),
            "ReduceSum",
            vec![Some(sq), Some(ax_m1)],
            vec![red],
        );
        r.attributes.insert("keepdims".into(), Attribute::Int(1));
        g.insert_node(r);
        next_id += 1;
        g.insert_node(Node::new(
            NodeId(next_id),
            "Add",
            vec![Some(red), Some(eps_v)],
            vec![shft],
        ));
        next_id += 1;
        g.insert_node(Node::new(
            NodeId(next_id),
            "Sqrt",
            vec![Some(shft)],
            vec![rt],
        ));
        next_id += 1;
        g.insert_node(Node::new(
            NodeId(next_id),
            "Div",
            vec![Some(src), Some(rt)],
            vec![div],
        ));
        next_id += 1;
        g.insert_node(Node::new(
            NodeId(next_id),
            "Reshape",
            vec![Some(div), Some(sh_3)],
            vec![flat],
        ));
        next_id += 1;
        flat
    };
    let q_norm = add_l2(q_4d, qh, q_eps);
    let k_norm = add_l2(k_4d, kh, k_eps);

    let la_out = g.create_value(DataType::Float32, static_shape([1, 1, v_ch]));
    let la_present = g.create_value(DataType::Float32, static_shape([1, sh, dk, dv]));
    let la_4d = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let normed = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let sig_g = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let out = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let sh_la4 = c_i64(&mut g, &[1, 1, sh as i64, dv as i64]);

    let mut la = Node::new(
        NodeId(next_id),
        "LinearAttention",
        vec![
            Some(q_norm),
            Some(k_norm),
            Some(v_sl),
            Some(la_past),
            Some(decay),
            Some(beta),
        ],
        vec![la_out, la_present],
    );
    la.set_domain("com.microsoft");
    la.version = Some(1);
    la.attributes
        .insert("q_num_heads".into(), Attribute::Int(qh as i64));
    la.attributes
        .insert("kv_num_heads".into(), Attribute::Int(sh as i64));
    la.attributes.insert(
        "update_rule".into(),
        Attribute::String("gated_delta".into()),
    );
    la.attributes
        .insert("scale".into(), Attribute::Float(scale_val));
    g.insert_node(la);
    next_id += 1;
    g.insert_node(Node::new(
        NodeId(next_id),
        "Reshape",
        vec![Some(la_out), Some(sh_la4)],
        vec![la_4d],
    ));
    next_id += 1;
    let mut rms = Node::new(
        NodeId(next_id),
        "RMSNormalization",
        vec![Some(la_4d), Some(rms_scale)],
        vec![normed],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(rms_eps));
    g.insert_node(rms);
    next_id += 1;
    let gate = if permuted {
        let tr = g.create_value(DataType::Float32, static_shape([1, 1, 2, 2, dv]));
        let view = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
        let mut tp = Node::new(NodeId(next_id), "Transpose", vec![Some(gate)], vec![tr]);
        tp.attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2, 4]));
        g.insert_node(tp);
        next_id += 1;
        g.insert_node(Node::new(
            NodeId(next_id),
            "Reshape",
            vec![Some(tr), Some(sh_la4)],
            vec![view],
        ));
        next_id += 1;
        view
    } else {
        gate
    };
    g.insert_node(Node::new(
        NodeId(next_id),
        "Sigmoid",
        vec![Some(gate)],
        vec![sig_g],
    ));
    next_id += 1;
    g.insert_node(Node::new(
        NodeId(next_id),
        "Mul",
        vec![Some(normed), Some(sig_g)],
        vec![out],
    ));
    g.add_output(out);
    g.add_output(la_present);
    g.add_output(conv_present);

    let Some(device) = device else {
        return super::super::assert_single_shader(&g);
    };
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let g = crate::drift::graph::replay::planned(g, "LinearAttention")?;
    let exec = crate::drift::graph::compile(&device, &g)?;
    let cxv: Vec<f32> = (0..input_channels)
        .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.08)
        .collect();
    let cwv: Vec<f32> = (0..total_ch * taps)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.05)
        .collect();
    let cpv: Vec<f32> = (0..total_ch * history)
        .map(|i| ((i * 11 % 17) as f32 - 8.0) * 0.06)
        .collect();
    let lpv: Vec<f32> = (0..sh * dk * dv)
        .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.03)
        .collect();
    let decv = vec![-0.2_f32, -0.4, -0.1, -0.3];
    let betv = vec![0.3_f32, 0.5, 0.7, 0.4];
    let rscv: Vec<f32> = (0..dv).map(|i| 0.5 + (i % 16) as f32 * 0.04).collect();
    let gv: Vec<f32> = (0..sh * dv)
        .map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.15)
        .collect();

    let b_cx = shared(&device, &cxv)?;
    let b_cw = shared(&device, &cwv)?;
    let b_cp = shared(&device, &cpv)?;
    let b_lp = shared(&device, &lpv)?;
    let b_d = shared(&device, &decv)?;
    let b_b = shared(&device, &betv)?;
    let b_r = shared(&device, &rscv)?;
    let b_g = shared(&device, &gv)?;
    let mut o_out = device.allocate(sh * dv * 4, true)?;
    let mut o_lpres = device.allocate(sh * dk * dv * 4, true)?;
    let mut o_cpres = device.allocate(total_ch * history * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec,
        inputs: &[
            b_cx.span(0..cxv.len() * 4)?,
            b_cw.span(0..cwv.len() * 4)?,
            b_cp.span(0..cpv.len() * 4)?,
            b_lp.span(0..lpv.len() * 4)?,
            b_d.span(0..decv.len() * 4)?,
            b_b.span(0..betv.len() * 4)?,
            b_r.span(0..rscv.len() * 4)?,
            b_g.span(0..gv.len() * 4)?,
        ],
        outputs: &[
            o_out.span(0..sh * dv * 4)?,
            o_lpres.span(0..sh * dk * dv * 4)?,
            o_cpres.span(0..total_ch * history * 4)?,
        ],
    }])?;

    // CPU reference for CausalConv+SiLU+L2 -> LinearAttention+GatedRms.
    let mut conv_out = vec![0.0_f32; total_ch];
    let mut exp_cpres = vec![0.0_f32; total_ch * history];
    for c in 0..total_ch {
        let h0 = cpv[c * history];
        let h1 = cpv[c * history + 1];
        let h2 = cpv[c * history + 2];
        let cur = cxv[c];
        exp_cpres[c * history] = h1;
        exp_cpres[c * history + 1] = h2;
        exp_cpres[c * history + 2] = cur;
        let w = &cwv[c * taps..(c + 1) * taps];
        let sum = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * cur;
        conv_out[c] = sum / (1.0 + (-sum).exp());
    }
    let mut qv = conv_out[..q_ch].to_vec();
    for h in 0..qh {
        let sl = &mut qv[h * dk..(h + 1) * dk];
        let denom = (sl.iter().map(|v| v * v).sum::<f32>() + q_eps).sqrt();
        for v in sl {
            *v /= denom;
        }
    }
    let mut kv = conv_out[q_ch..q_ch + k_ch].to_vec();
    for h in 0..kh {
        let sl = &mut kv[h * dk..(h + 1) * dk];
        let denom = (sl.iter().map(|v| v * v).sum::<f32>() + k_eps).sqrt();
        for v in sl {
            *v /= denom;
        }
    }
    let vv = &conv_out[q_ch + k_ch..];
    let mut exp_out = vec![0.0_f32; sh * dv];
    let mut exp_lpres = vec![0.0_f32; sh * dk * dv];
    for h in 0..sh {
        let kh_i = h / (sh / kh);
        let qh_i = h / (sh / qh);
        let factor = decv[h].exp();
        let mut ret = vec![0.0_f32; dv];
        for i in 0..dk {
            for j in 0..dv {
                let s = lpv[(h * dk + i) * dv + j] * factor;
                ret[j] += s * kv[kh_i * dk + i];
            }
        }
        let mut raw = vec![0.0_f32; dv];
        for i in 0..dk {
            for j in 0..dv {
                let upd = (vv[h * dv + j] - ret[j]) * betv[h];
                let ns = lpv[(h * dk + i) * dv + j] * factor + upd * kv[kh_i * dk + i];
                exp_lpres[(h * dk + i) * dv + j] = ns;
                raw[j] += ns * qv[qh_i * dk + i];
            }
        }
        let mut sq = 0.0_f32;
        for v_j in &mut raw {
            *v_j *= scale_val;
            sq += *v_j * *v_j;
        }
        let rms_v = (sq / dv as f32 + rms_eps).sqrt();
        for j in 0..dv {
            let gate_head = if permuted { (h % 2) * 2 + h / 2 } else { h };
            let sig = 1.0 / (1.0 + (-gv[gate_head * dv + j]).exp());
            exp_out[h * dv + j] = (raw[j] / rms_v) * rscv[j] * sig;
        }
    }

    assert!(
        max_abs_difference(o_cpres.host_bytes()?, &exp_cpres) < 1e-6,
        "conv_present mismatch"
    );
    assert!(
        max_abs_difference(o_lpres.host_bytes()?, &exp_lpres) < 1e-5,
        "la_present mismatch"
    );
    assert!(
        max_abs_difference(o_out.host_bytes()?, &exp_out) < 1e-4,
        "conv+LA+GatedRms output mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_router_packed_grouped() -> anyhow::Result<()> {
    check_router_packed_grouped(Some(metal_device()?), 4, false)?;
    check_router_packed_grouped(Some(metal_device()?), 8, false)?;
    check_router_packed_grouped(Some(metal_device()?), 8, true)?;
    check_router_packed_grouped(Some(metal_device()?), 16, false)?;
    check_router_packed_grouped(Some(metal_device()?), 16, true)?;
    // Seventeen candidates tie for sixteen positions across a 128-channel
    // boundary. Include the last slot of a lane and zero probabilities.
    let mut scores = vec![-1000.0; 1024];
    scores[892..900].fill(0.0);
    scores[1015..].fill(0.0);
    check_packed_scores(Some(metal_device()?), 16, scores, 1)?;
    check_packed_scores(Some(metal_device()?), 8, mixed_router_rows(), 3)
}

#[test]
fn topk_router_fuses_into_q4k_experts_only_for_private_routes() -> anyhow::Result<()> {
    check_router_packed_grouped(None, 4, false)?;
    check_router_packed_grouped(None, 16, false)?;
    check_packed_scores(None, 8, mixed_router_rows(), 3)?;
    check_packed_scores(None, 8, vec![0.; 128 * 8], 8)?;
    check_packed_scores(None, 8, vec![0.; 128 * 9], 9)
}

fn mixed_router_rows() -> Vec<f32> {
    // Select disjoint experts on either side of a row with tied scores.
    (0..128)
        .map(|i| i as f32 * 0.25)
        .chain([0.; 128])
        .chain((0..128).map(|i| -((i as f32 - 64.).abs())))
        .collect()
}

fn check_router_packed_grouped(
    device: Option<Device>,
    top_k: usize,
    tied: bool,
) -> anyhow::Result<()> {
    let scores = (0..128)
        .map(|i| {
            if tied {
                0.0
            } else {
                (((i * 37) % 101) as f32 - 50.0) * 0.04
            }
        })
        .collect();
    check_packed_scores(device, top_k, scores, 1)
}

fn check_packed_scores(
    device: Option<Device>,
    top_k: usize,
    sv: Vec<f32>,
    tokens: usize,
) -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, TensorData, WeightRef,
        dequantize_packed::Format, static_shape,
    };
    use std::sync::Arc;

    let experts = sv.len() / tokens;
    let hidden = 256usize;
    let inter = 256usize;
    let (q4k_w, q4k_b) = Format::Q4K.block();
    let gate_bytes = experts * inter * (hidden / q4k_w) * q4k_b;
    let down_bytes = experts * hidden * (inter / q4k_w) * q4k_b;

    let build_graph = || {
        let mut g = ir();
        g.set_opset_import(String::new(), 29);
        g.set_opset_import(RUNTIME_DOMAIN, 1);
        let x = g.create_value(DataType::Float32, static_shape([tokens, hidden]));
        let scores = g.create_value(DataType::Float32, static_shape([tokens, experts]));
        let w_gate = g.create_value(DataType::Uint8, static_shape([gate_bytes]));
        let w_up = g.create_value(DataType::Uint8, static_shape([gate_bytes]));
        let w_down = g.create_value(DataType::Uint8, static_shape([down_bytes]));
        for id in [x, scores, w_gate, w_up, w_down] {
            g.add_input(id);
        }

        let probs = g.create_value(DataType::Float32, static_shape([tokens, experts]));
        let selected = g.create_value(DataType::Float32, static_shape([tokens, top_k]));
        let indices = g.create_value(DataType::Int64, static_shape([tokens, top_k]));
        let sum = g.create_value(DataType::Float32, static_shape([tokens, 1]));
        let denom = g.create_value(DataType::Float32, static_shape([tokens, 1]));
        let weights = g.create_value(DataType::Float32, static_shape([tokens, top_k]));
        let out = g.create_value(DataType::Float32, static_shape([tokens, hidden]));

        let mut constant = |dtype, dims: Vec<usize>, data: Vec<u8>| {
            let v = g.create_value(dtype, static_shape(dims.iter().copied()));
            g.set_initializer(
                v,
                WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, data))),
            );
            v
        };
        let k_val = constant(
            DataType::Int64,
            vec![1],
            (top_k as i64).to_le_bytes().to_vec(),
        );
        let axis = constant(DataType::Int64, vec![1], 1_i64.to_le_bytes().to_vec());
        let floor = constant(DataType::Float32, vec![], 1e-20_f32.to_le_bytes().to_vec());

        g.insert_node(Node::new(
            NodeId(0),
            "Softmax",
            vec![Some(scores)],
            vec![probs],
        ));
        g.insert_node(Node::new(
            NodeId(1),
            "TopK",
            vec![Some(probs), Some(k_val)],
            vec![selected, indices],
        ));
        let mut rsum = Node::new(
            NodeId(2),
            "ReduceSum",
            vec![Some(selected), Some(axis)],
            vec![sum],
        );
        rsum.attributes.insert("keepdims".into(), Attribute::Int(1));
        g.insert_node(rsum);
        g.insert_node(Node::new(
            NodeId(3),
            "Clip",
            vec![Some(sum), Some(floor)],
            vec![denom],
        ));
        g.insert_node(Node::new(
            NodeId(4),
            "Div",
            vec![Some(selected), Some(denom)],
            vec![weights],
        ));

        let mut pg = Node::new(
            NodeId(5),
            nxrt_ir::quantized_grouped::PACKED_EXPERT_MLP_OP,
            vec![
                Some(x),
                Some(w_gate),
                Some(indices),
                Some(w_up),
                Some(w_down),
                Some(weights),
            ],
            vec![out],
        );
        pg.set_domain(RUNTIME_DOMAIN);
        pg.version = Some(1);
        pg.attributes
            .insert("format".into(), Attribute::String("gguf:q4_k".into()));
        pg.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![experts as i64, inter as i64, hidden as i64]),
        );
        pg.attributes
            .insert("up_format".into(), Attribute::String("gguf:q4_k".into()));
        pg.attributes.insert(
            "up_shape".into(),
            Attribute::Ints(vec![experts as i64, inter as i64, hidden as i64]),
        );
        pg.attributes
            .insert("down_format".into(), Attribute::String("gguf:q4_k".into()));
        pg.attributes.insert(
            "down_shape".into(),
            Attribute::Ints(vec![experts as i64, hidden as i64, inter as i64]),
        );
        pg.attributes
            .insert("mixture_selections".into(), Attribute::Int(top_k as i64));
        g.insert_node(pg);
        g.add_output(out);
        (g, weights, indices)
    };

    let (g_fused, weights, indices) = build_graph();
    let mut g_ref = g_fused.clone();
    g_ref.add_output(weights);
    let Some(device) = device else {
        let ports = |graph: &nxrt_ir::Graph| {
            super::super::record_shader_ports(|api| {
                let device = Device::open_device(api, 0)?;
                crate::drift::graph::compile(&device, graph)?;
                Ok(())
            })
        };
        let separate = [(1, 2), (4, 1), (4, 1)];
        if tokens > 8 {
            assert_eq!(ports(&g_fused)?, separate);
            return Ok(());
        }
        // The gate/up shader also emits weights and indices for the down mixture.
        assert_eq!(ports(&g_fused)?, [(4, 3), (4, 1)]);
        if tokens > 1 {
            // The expert ID fits, but the split banks need a shared vector too.
            let small = super::super::record_shader_ports_with_limits::<64, 16>(|api| {
                let device = Device::open_device(api, 0)?;
                crate::drift::graph::compile(&device, &g_fused)?;
                Ok(())
            })?;
            assert_eq!(small, separate);
        }
        let limited = super::super::record_shader_ports_with_limits::<128, 0>(|api| {
            let device = Device::open_device(api, 0)?;
            crate::drift::graph::compile(&device, &g_fused)?;
            Ok(())
        })?;
        assert_eq!(limited, separate);
        // Either public route output must keep the standalone router.
        assert_eq!(ports(&g_ref)?, separate);
        let mut export_indices = g_fused;
        export_indices.add_output(indices);
        assert_eq!(ports(&export_indices)?, separate);
        return Ok(());
    };
    let exe_ref = crate::drift::graph::compile(&device, &g_ref)?;

    let xv: Vec<f32> = (0..tokens * hidden)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
        .collect();
    let make_q4k = |total_bytes: usize, seed: usize| -> Vec<u8> {
        let mut buf = vec![0u8; total_bytes];
        for (bi, blk) in buf.chunks_exact_mut(q4k_b).enumerate() {
            for (li, byte) in blk.iter_mut().enumerate() {
                *byte = ((bi * 29 + li * 17 + seed) % 251) as u8;
            }
            blk[..2].copy_from_slice(&0x2c00u16.to_le_bytes()); // small finite f16 scale
            blk[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
        }
        buf
    };
    let wg_bytes = make_q4k(gate_bytes, 3);
    let wu_bytes = make_q4k(gate_bytes, 11);
    let wd_bytes = make_q4k(down_bytes, 23);

    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let g_fused = crate::drift::graph::replay::planned_with_inputs(
        g_fused,
        "RoutedExpert",
        &[
            &float_bytes(&xv),
            &float_bytes(&sv),
            &wg_bytes,
            &wu_bytes,
            &wd_bytes,
        ],
    )?;
    #[cfg(feature = "fusion-ablation")]
    {
        // No public source remains to recover the missing shader resources.
        let mut limited = device.api().clone();
        limited.test_workgroup_limit = 0;
        let err = crate::drift::graph::prepare(limited, &g_fused)
            .err()
            .expect("reject undersized private RoutedExpert replay");
        assert!(err.to_string().contains("bytes=0"), "{err}");
    }

    let exe_fused = crate::drift::graph::compile(&device, &g_fused)?;
    let b_x = shared(&device, &xv)?;
    let b_s = shared(&device, &sv)?;
    let mut b_wg = device.allocate(gate_bytes, true)?;
    b_wg.host_bytes()?.copy_from_slice(&wg_bytes);
    let mut b_wu = device.allocate(gate_bytes, true)?;
    b_wu.host_bytes()?.copy_from_slice(&wu_bytes);
    let mut b_wd = device.allocate(down_bytes, true)?;
    b_wd.host_bytes()?.copy_from_slice(&wd_bytes);

    let mut out_fused = device.allocate(tokens * hidden * 4, true)?;
    let mut out_ref = device.allocate(tokens * hidden * 4, true)?;
    let out_w = device.allocate(tokens * top_k * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exe_fused,
        inputs: &[
            b_x.span(0..tokens * hidden * 4)?,
            b_s.span(0..tokens * experts * 4)?,
            b_wg.span(0..gate_bytes)?,
            b_wu.span(0..gate_bytes)?,
            b_wd.span(0..down_bytes)?,
        ],
        outputs: &[out_fused.span(0..tokens * hidden * 4)?],
    }])?;
    device.execute(&[Dispatch {
        executable: &exe_ref,
        inputs: &[
            b_x.span(0..tokens * hidden * 4)?,
            b_s.span(0..tokens * experts * 4)?,
            b_wg.span(0..gate_bytes)?,
            b_wu.span(0..gate_bytes)?,
            b_wd.span(0..down_bytes)?,
        ],
        outputs: &[
            out_ref.span(0..tokens * hidden * 4)?,
            out_w.span(0..tokens * top_k * 4)?,
        ],
    }])?;
    let ref_vals: Vec<f32> = out_ref
        .host_bytes()?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let diff = max_abs_difference(out_fused.host_bytes()?, &ref_vals);
    assert_eq!(
        diff, 0.0,
        "fused router+packed_grouped must be bit-exact to unfused (diff={diff})"
    );
    Ok(())
}
