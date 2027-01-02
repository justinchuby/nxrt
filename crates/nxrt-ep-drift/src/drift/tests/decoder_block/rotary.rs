use super::*;

#[test]
fn linear_attention_fuses_gated_rms() -> anyhow::Result<()> {
    check_la_gated_rms(None)
}

#[cfg(feature = "fusion-ablation")]
pub(super) fn observe_fusions(device: &Device) -> anyhow::Result<Device> {
    let mut api = device.api().clone();
    api.ablation = nxrt_optimizer::ablation::Ablation::default().observed();
    Ok(Device::open_device(api, 0)?)
}

pub(super) fn check_la_gated_rms(device: Option<Device>) -> anyhow::Result<()> {
    for (dk, dv, fused) in [
        (64, 128, true),
        (72, 128, false),
        (128, 124, true),
        (256, 128, true),
        (272, 128, false),
    ] {
        check_readout_width(device.as_ref(), dk, dv, fused)?;
    }
    Ok(())
}

fn check_readout_width(
    device: Option<&Device>,
    dk: usize,
    dv: usize,
    fused: bool,
) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, WeightRef, static_shape};

    let add_i64 = |g: &mut nxrt_ir::Graph, vals: &[i64]| {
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

    let qh = 2usize;
    let kh = 2usize;
    let sh = 4usize;
    let eps = 1e-5_f32;
    let scale_val = 1.0f32 / (dk as f32).sqrt();

    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import("com.microsoft", 1);
    let q = g.create_value(DataType::Float32, static_shape([1, 1, qh * dk]));
    let k = g.create_value(DataType::Float32, static_shape([1, 1, kh * dk]));
    let v = g.create_value(DataType::Float32, static_shape([1, 1, sh * dv]));
    let past = g.create_value(DataType::Float32, static_shape([1, sh, dk, dv]));
    let decay = g.create_value(DataType::Float32, static_shape([1, 1, sh]));
    let beta = g.create_value(DataType::Float32, static_shape([1, 1, sh]));
    let rms_scale = g.create_value(DataType::Float32, static_shape([dv]));
    let gate = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    for id in [q, k, v, past, decay, beta, rms_scale, gate] {
        g.add_input(id);
    }
    let la_out = g.create_value(DataType::Float32, static_shape([1, 1, sh * dv]));
    let present = g.create_value(DataType::Float32, static_shape([1, sh, dk, dv]));
    let la_4d = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let normed = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let sig_g = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let out = g.create_value(DataType::Float32, static_shape([1, 1, sh, dv]));
    let sh_4d = add_i64(&mut g, &[1, 1, sh as i64, dv as i64]);

    let mut la = Node::new(
        NodeId(0),
        "LinearAttention",
        vec![
            Some(q),
            Some(k),
            Some(v),
            Some(past),
            Some(decay),
            Some(beta),
        ],
        vec![la_out, present],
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
    g.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(la_out), Some(sh_4d)],
        vec![la_4d],
    ));
    let mut rms = Node::new(
        NodeId(2),
        "RMSNormalization",
        vec![Some(la_4d), Some(rms_scale)],
        vec![normed],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    g.insert_node(rms);
    g.insert_node(Node::new(
        NodeId(3),
        "Sigmoid",
        vec![Some(gate)],
        vec![sig_g],
    ));
    g.insert_node(Node::new(
        NodeId(4),
        "Mul",
        vec![Some(normed), Some(sig_g)],
        vec![out],
    ));
    g.add_output(out);
    g.add_output(present);

    // The provider rewrite must leave this candidate for the larger
    // linear-attention kernel, including through its static view.
    let mut candidate = g.clone();
    nxrt_ir::graph_rewrite::OptimizationPass::run(
        &crate::drift::graph::FuseGatedRms,
        &mut candidate,
        &nxrt_ir::graph_rewrite::PassContext::new(),
    )?;
    assert_eq!(candidate.num_nodes(), g.num_nodes());

    let Some(device) = device else {
        if fused {
            return super::super::assert_single_shader(&g);
        }
        let ports = super::super::record_shader_ports(|api| {
            let device = Device::open_device(api, 0)?;
            crate::drift::graph::compile(&device, &g)?;
            Ok(())
        })?;
        assert!(ports.len() > 1);
        return Ok(());
    };
    #[cfg(feature = "fusion-ablation")]
    let observed = observe_fusions(device)?;
    #[cfg(feature = "fusion-ablation")]
    let device = &observed;
    let exec = crate::drift::graph::compile(device, &g)?;
    #[cfg(feature = "fusion-ablation")]
    if fused {
        use crate::fusion::Rules;
        let counts = device.api().ablation.snapshot();
        let rms = &counts[&Rules::DriftGatedRms];
        assert_eq!((rms.proposals, rms.changed), (1, 0));
        assert_eq!(counts[&Rules::DriftLaGatedRms].changed, 1);
    }
    let qv: Vec<f32> = (0..qh * dk)
        .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.1)
        .collect();
    let kv: Vec<f32> = (0..kh * dk)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1)
        .collect();
    let vv: Vec<f32> = (0..sh * dv)
        .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.1)
        .collect();
    let pv: Vec<f32> = (0..sh * dk * dv)
        .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.05)
        .collect();
    let decv = vec![-0.2_f32, -0.4, -0.1, -0.3];
    let betv = vec![0.3_f32, 0.5, 0.7, 0.4];
    let rscv: Vec<f32> = (0..dv).map(|i| 0.5 + i as f32 * 0.05).collect();
    let gv: Vec<f32> = (0..sh * dv)
        .map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.2)
        .collect();
    let bq = shared(device, &qv)?;
    let bk = shared(device, &kv)?;
    let bv = shared(device, &vv)?;
    let bp = shared(device, &pv)?;
    let bd = shared(device, &decv)?;
    let bb = shared(device, &betv)?;
    let br = shared(device, &rscv)?;
    let bg = shared(device, &gv)?;
    let mut o_out = device.allocate(sh * dv * 4, true)?;
    let mut o_pres = device.allocate(sh * dk * dv * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec,
        inputs: &[
            bq.span(0..qv.len() * 4)?,
            bk.span(0..kv.len() * 4)?,
            bv.span(0..vv.len() * 4)?,
            bp.span(0..pv.len() * 4)?,
            bd.span(0..decv.len() * 4)?,
            bb.span(0..betv.len() * 4)?,
            br.span(0..rscv.len() * 4)?,
            bg.span(0..gv.len() * 4)?,
        ],
        outputs: &[
            o_out.span(0..sh * dv * 4)?,
            o_pres.span(0..sh * dk * dv * 4)?,
        ],
    }])?;

    // Compute CPU reference for LinearAttention + GatedRms.
    let mut exp_out = vec![0.0f32; sh * dv];
    let mut exp_pres = vec![0.0f32; sh * dk * dv];
    for h in 0..sh {
        let kh_i = h / (sh / kh);
        let qh_i = h / (sh / qh);
        let factor = decv[h].exp();
        let mut ret = vec![0.0f32; dv];
        for i in 0..dk {
            for j in 0..dv {
                let s = pv[(h * dk + i) * dv + j] * factor;
                ret[j] += s * kv[kh_i * dk + i];
            }
        }
        let mut raw = vec![0.0f32; dv];
        for i in 0..dk {
            for j in 0..dv {
                let upd = (vv[h * dv + j] - ret[j]) * betv[h];
                let ns = pv[(h * dk + i) * dv + j] * factor + upd * kv[kh_i * dk + i];
                exp_pres[(h * dk + i) * dv + j] = ns;
                raw[j] += ns * qv[qh_i * dk + i];
            }
        }
        let mut sq = 0.0f32;
        for v_j in &mut raw {
            *v_j *= scale_val;
            sq += *v_j * *v_j;
        }
        let rms_v = (sq / dv as f32 + eps).sqrt();
        for j in 0..dv {
            let sig = 1.0 / (1.0 + (-gv[h * dv + j]).exp());
            exp_out[h * dv + j] = (raw[j] / rms_v) * rscv[j] * sig;
        }
    }
    let diff_out = max_abs_difference(o_out.host_bytes()?, &exp_out);
    let diff_pres = max_abs_difference(o_pres.host_bytes()?, &exp_pres);
    let got_out: Vec<f32> = o_out
        .host_bytes()?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert!(
        diff_out < 1e-4 && diff_pres < 1e-4,
        "LinearAttention + GatedRms mismatch: out={diff_out} pres={diff_pres}\ngot={:?}\nexp={:?}",
        &got_out[..16],
        &exp_out[..16]
    );

    Ok(())
}

#[test]
fn q8_projection_fuses_half_pair() -> anyhow::Result<()> {
    check_q8_half_pair(None)
}

pub(super) fn check_q8_half_pair(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, static_shape};
    // An odd number of Q8 slices puts the bank boundary inside a
    // workgroup and leaves one idle subgroup in the last group.
    let depth = 512usize;
    let q8_cols = 2052usize;
    let half_cols = 16usize;
    let mut p_q8 = vec![0_u8; q8_cols * (depth / 32) * 34];
    for (i, block) in p_q8.chunks_exact_mut(34).enumerate() {
        let scale = 0.0625 * (1.0 + (i % 3) as f32 * 0.5);
        block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
        for (j, q) in block[2..].iter_mut().enumerate() {
            *q = ((((i * 5 + j * 3) % 15) as i8) - 7) as u8;
        }
    }
    let half_f32: Vec<f32> = (0..half_cols * depth)
        .map(|i| (((i * 7 % 19) as f32) - 9.0) * 0.0625)
        .collect();
    let p_bf16: Vec<u8> = half_f32
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let act_v: Vec<f32> = (0..depth)
        .map(|i| ((i * 11 % 23) as f32 - 11.0) / 32.0)
        .collect();

    let mut g2 = ir();
    g2.set_opset_import(String::new(), 29);
    g2.set_opset_import(RUNTIME_DOMAIN, 1);
    let x = g2.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let wq = g2.create_value(DataType::Uint8, static_shape([p_q8.len()]));
    let wh = g2.create_value(DataType::BFloat16, static_shape([half_cols, depth]));
    for id in [x, wq, wh] {
        g2.add_input(id);
    }
    let oq = g2.create_value(DataType::Float32, static_shape([1, 1, q8_cols]));
    let oh = g2.create_value(DataType::Float32, static_shape([1, 1, half_cols]));
    let mut nq = Node::new(
        NodeId(0),
        nxrt_ir::packed_matmul::OP,
        vec![Some(x), Some(wq)],
        vec![oq],
    );
    nq.set_domain(RUNTIME_DOMAIN);
    nq.version = Some(1);
    nq.attributes.insert(
        "format".into(),
        Attribute::String(nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
    );
    nq.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![q8_cols as i64, depth as i64]),
    );
    g2.insert_node(nq);
    let cast_h = g2.create_value(DataType::Float32, static_shape([half_cols, depth]));
    let rhs_h = g2.create_value(DataType::Float32, static_shape([depth, half_cols]));
    let mut cast_node = Node::new(NodeId(1), "Cast", vec![Some(wh)], vec![cast_h]);
    cast_node.attributes.insert("to".into(), Attribute::Int(1));
    g2.insert_node(cast_node);
    g2.insert_node(Node::new(
        NodeId(2),
        "Transpose",
        vec![Some(cast_h)],
        vec![rhs_h],
    ));
    g2.insert_node(Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(x), Some(rhs_h)],
        vec![oh],
    ));
    g2.add_output(oq);
    let biased = channel_add(&mut g2, oh, true);
    g2.add_output(biased);

    let Some(device) = device else {
        use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
        let mut mixed = g2.clone();
        nxrt_optimizer::packed_matmul::ParallelPackedMatMulFusion::selecting(
            crate::packed_matmul::parallel::accepts,
        )
        .run(&mut mixed, &PassContext::new())?;
        let mut bad = mixed.clone();
        bad.value_mut(wq).set_shape(static_shape([p_q8.len() - 4]));
        crate::drift::graph::FuseMixed.run(&mut bad, &PassContext::new())?;
        assert!(bad.nodes().values().all(|n| n.op_type != "Q8HalfPair"));
        let mut exposed = mixed.clone();
        exposed.add_output(oh);
        crate::drift::graph::FuseMixed.run(&mut exposed, &PassContext::new())?;
        assert!(exposed.nodes().values().any(|n| n.op_type == "Add"));
        assert!(
            exposed
                .nodes()
                .values()
                .any(|n| n.op_type == "Q8HalfPair" && n.inputs().len() == 3)
        );
        crate::drift::graph::FuseMixed.run(&mut mixed, &PassContext::new())?;
        let pair = mixed
            .nodes()
            .values()
            .find(|n| n.op_type == "Q8HalfPair")
            .unwrap();
        assert!(crate::drift::graph::standalone_graph_op(&mixed, pair));
        assert_eq!(pair.inputs()[1], Some(wh));
        assert_eq!(pair.outputs(), [Some(biased), Some(oq)]);

        return super::super::assert_single_shader(&g2);
    };
    let exec2 = crate::drift::graph::compile(&device, &g2)?;
    let bx = shared(&device, &act_v)?;
    let mut bwq = device.allocate(p_q8.len(), true)?;
    bwq.host_bytes()?.copy_from_slice(&p_q8);
    let mut bwh = device.allocate(p_bf16.len(), true)?;
    bwh.host_bytes()?.copy_from_slice(&p_bf16);
    let bias = shared(&device, &vec![0.5; half_cols])?;
    let mut out_q = device.allocate(q8_cols * 4, true)?;
    let mut out_h = device.allocate(half_cols * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec2,
        inputs: &[
            bx.span(0..depth * 4)?,
            bwq.span(0..p_q8.len())?,
            bwh.span(0..p_bf16.len())?,
            bias.span(0..half_cols * 4)?,
        ],
        outputs: &[out_q.span(0..q8_cols * 4)?, out_h.span(0..half_cols * 4)?],
    }])?;

    let exp_q = q8_reference(&p_q8, &act_v);
    let exp_h: Vec<f32> = (0..half_cols)
        .map(|col| {
            (0..depth)
                .map(|k| half::bf16::from_f32(half_f32[col * depth + k]).to_f32() * act_v[k])
                .sum::<f32>()
                + 0.5
        })
        .collect();
    assert!(
        max_abs_difference(out_q.host_bytes()?, &exp_q) < 1e-4,
        "Q8HalfPair Q8 output mismatch"
    );
    assert!(
        max_abs_difference(out_h.host_bytes()?, &exp_h) < 1e-4,
        "Q8HalfPair BF16 output mismatch"
    );

    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    for ty in [DataType::BFloat16, DataType::Float16] {
        let mut graph = g2.clone();
        graph.value_mut(wh).set_dtype(ty);
        let half_bytes: Vec<_> = half_f32
            .iter()
            .flat_map(|&v| {
                if ty == DataType::Float16 {
                    half::f16::from_f32(v).to_le_bytes()
                } else {
                    half::bf16::from_f32(v).to_le_bytes()
                }
            })
            .collect();
        let mut wire = crate::drift::graph::check_replay(
            graph,
            crate::fusion::Rules::DriftQ8HalfPair,
            "Q8HalfPair",
            |exe| {
                let mut values = vec![
                    act_v.clone(),
                    bank_words(&p_q8),
                    bank_words(&half_bytes),
                    vec![0.5; half_cols],
                    vec![f32::NAN; q8_cols],
                    vec![f32::NAN; half_cols],
                ];
                host_run(exe, &mut values, &[0, 1, 2, 3], &[4, 5])?;
                for (actual, expected) in values[4..].iter().zip([&exp_q, &exp_h]) {
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| (a - b).abs() < 1e-4)
                    );
                }
                Ok(())
            },
        )?;
        let node = wire
            .nodes()
            .values()
            .find(|n| n.op_type == "Q8HalfPair")
            .unwrap();
        assert!(matches!(
            node.inputs(),
            [Some(_), Some(_), Some(_), Some(_)]
        ));
        let half = node.inputs()[1].unwrap();
        assert_eq!(wire.value(half).dtype(), ty);
        wire.value_mut(half).set_dtype(DataType::Float32);
        assert!(!crate::drift::graph::admits_source(&wire));
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_rms_rotary_and_scatter_pair() -> anyhow::Result<()> {
    check_partial_rotary(Some(metal_device()?))?;
    check_cache_pair(true)
}

#[test]
fn rms_fuses_partial_rotary_through_singleton_views() -> anyhow::Result<()> {
    check_partial_rotary(None)
}

#[test]
fn cache_fuses_paired_scatter_with_shared_position() -> anyhow::Result<()> {
    check_cache_pair(false)
}

pub(super) fn add_i64(g: &mut nxrt_ir::Graph, vals: &[i64]) -> nxrt_ir::ValueId {
    use nxrt_ir::{DataType, WeightRef, static_shape};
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
}

// Include a partially occupied final stripe and rotation across stripe boundaries.
pub(super) const RMS_ROTARY_SHAPES: [(usize, usize); 5] =
    [(32, 16), (256, 128), (388, 264), (512, 128), (512, 504)];

fn check_partial_rotary(device: Option<Device>) -> anyhow::Result<()> {
    for (width, rotary) in RMS_ROTARY_SHAPES {
        check_partial_rotary_shape(device.as_ref(), width, rotary)?;
    }
    Ok(())
}

fn check_partial_rotary_shape(
    device: Option<&Device>,
    width: usize,
    rotary: usize,
) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};
    // RMSNormalization through singleton reshapes followed by partial split-half RoPE.
    let heads = 2usize;
    let half = rotary / 2;
    let eps = 1e-5_f32;
    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    let x_flat = g.create_value(DataType::Float32, static_shape([1, 1, heads * width]));
    let scale = g.create_value(DataType::Float32, static_shape([1, width]));
    let cos = g.create_value(DataType::Float32, static_shape([1, 1, rotary]));
    let sin = g.create_value(DataType::Float32, static_shape([1, 1, rotary]));
    for id in [x_flat, scale, cos, sin] {
        g.add_input(id);
    }
    let sh_5d = add_i64(&mut g, &[1, 1, heads as i64, 1, width as i64]);
    let sh_4d = add_i64(&mut g, &[1, 1, heads as i64, width as i64]);
    let ax_neg1 = add_i64(&mut g, &[-1]);
    let ax_2 = add_i64(&mut g, &[2]);
    let z0 = add_i64(&mut g, &[0]);
    let e_rot = add_i64(&mut g, &[rotary as i64]);
    let e_half = add_i64(&mut g, &[half as i64]);
    let e_width = add_i64(&mut g, &[width as i64]);

    let x_5d = g.create_value(DataType::Float32, static_shape([1, 1, heads, 1, width]));
    let rms_5d = g.create_value(DataType::Float32, static_shape([1, 1, heads, 1, width]));
    let rms_4d = g.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
    let front = g.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
    let tail = g.create_value(
        DataType::Float32,
        static_shape([1, 1, heads, width - rotary]),
    );
    let first = g.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
    let second = g.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
    let neg_second = g.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
    let swapped = g.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
    let cos_4d = g.create_value(DataType::Float32, static_shape([1, 1, 1, rotary]));
    let sin_4d = g.create_value(DataType::Float32, static_shape([1, 1, 1, rotary]));
    let prod = g.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
    let cross = g.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
    let rot_out = g.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
    let full_out = g.create_value(DataType::Float32, static_shape([1, 1, heads, width]));

    g.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(x_flat), Some(sh_5d)],
        vec![x_5d],
    ));
    let mut rms = Node::new(
        NodeId(1),
        "RMSNormalization",
        vec![Some(x_5d), Some(scale)],
        vec![rms_5d],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    g.insert_node(rms);
    g.insert_node(Node::new(
        NodeId(2),
        "Reshape",
        vec![Some(rms_5d), Some(sh_4d)],
        vec![rms_4d],
    ));
    g.insert_node(Node::new(
        NodeId(3),
        "Slice",
        vec![Some(rms_4d), Some(z0), Some(e_rot), Some(ax_neg1)],
        vec![front],
    ));
    g.insert_node(Node::new(
        NodeId(4),
        "Slice",
        vec![Some(rms_4d), Some(e_rot), Some(e_width), Some(ax_neg1)],
        vec![tail],
    ));
    g.insert_node(Node::new(
        NodeId(5),
        "Slice",
        vec![Some(front), Some(z0), Some(e_half), Some(ax_neg1)],
        vec![first],
    ));
    g.insert_node(Node::new(
        NodeId(6),
        "Slice",
        vec![Some(front), Some(e_half), Some(e_rot), Some(ax_neg1)],
        vec![second],
    ));
    g.insert_node(Node::new(
        NodeId(7),
        "Neg",
        vec![Some(second)],
        vec![neg_second],
    ));
    let mut cat_sw = Node::new(
        NodeId(8),
        "Concat",
        vec![Some(neg_second), Some(first)],
        vec![swapped],
    );
    cat_sw.attributes.insert("axis".into(), Attribute::Int(-1));
    g.insert_node(cat_sw);
    g.insert_node(Node::new(
        NodeId(9),
        "Unsqueeze",
        vec![Some(cos), Some(ax_2)],
        vec![cos_4d],
    ));
    g.insert_node(Node::new(
        NodeId(10),
        "Unsqueeze",
        vec![Some(sin), Some(ax_2)],
        vec![sin_4d],
    ));
    g.insert_node(Node::new(
        NodeId(11),
        "Mul",
        vec![Some(front), Some(cos_4d)],
        vec![prod],
    ));
    g.insert_node(Node::new(
        NodeId(12),
        "Mul",
        vec![Some(swapped), Some(sin_4d)],
        vec![cross],
    ));
    g.insert_node(Node::new(
        NodeId(13),
        "Add",
        vec![Some(prod), Some(cross)],
        vec![rot_out],
    ));
    let mut cat_out = Node::new(
        NodeId(14),
        "Concat",
        vec![Some(rot_out), Some(tail)],
        vec![full_out],
    );
    cat_out.attributes.insert("axis".into(), Attribute::Int(-1));
    g.insert_node(cat_out);
    g.add_output(full_out);
    // A coefficient table can also be an output or serve another
    // consumer. Neither use may block fusion or lose the original view.
    let mut shared_views = g.clone();
    shared_views.add_output(cos_4d);
    let Some(device) = device else {
        super::super::assert_single_shader(&g)?;
        shared_views.add_output(sin_4d);
        let ports = super::super::record_shader_ports(|api| {
            let device = Device::open_device(api, 0)?;
            crate::drift::graph::compile(&device, &shared_views)?;
            Ok(())
        })?;
        assert!(ports.contains(&(4, 1)), "{ports:?}");
        return Ok(());
    };
    let extra = shared_views.create_value(DataType::Float32, static_shape([1, 1, 1, rotary]));
    shared_views.insert_node(Node::new(
        NodeId(15),
        "Neg",
        vec![Some(sin_4d)],
        vec![extra],
    ));
    shared_views.add_output(extra);
    let exec = crate::drift::graph::compile(device, &g)?;
    let xv: Vec<f32> = (0..heads * width)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.2)
        .collect();
    let sv: Vec<f32> = (0..width).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let cv: Vec<f32> = (0..rotary).map(|i| ((i as f32) * 0.17).cos()).collect();
    let snv: Vec<f32> = (0..rotary).map(|i| ((i as f32) * 0.17).sin()).collect();
    let bx = shared(device, &xv)?;
    let bs = shared(device, &sv)?;
    let bc = shared(device, &cv)?;
    let bsn = shared(device, &snv)?;
    let mut o_rot = device.allocate(heads * width * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec,
        inputs: &[
            bx.span(0..xv.len() * 4)?,
            bs.span(0..sv.len() * 4)?,
            bc.span(0..cv.len() * 4)?,
            bsn.span(0..snv.len() * 4)?,
        ],
        outputs: &[o_rot.span(0..heads * width * 4)?],
    }])?;
    let mut exp = vec![0.0f32; heads * width];
    for h in 0..heads {
        let row = &xv[h * width..(h + 1) * width];
        let rms_v = (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + eps).sqrt();
        let norm: Vec<f32> = row
            .iter()
            .zip(&sv)
            .map(|(&v, &s)| (v / rms_v) * s)
            .collect();
        for j in 0..width {
            exp[h * width + j] = if j < rotary {
                let other = if j < half {
                    -norm[j + half]
                } else {
                    norm[j - half]
                };
                norm[j] * cv[j] + other * snv[j]
            } else {
                norm[j]
            };
        }
    }
    #[cfg(all(target_os = "macos", feature = "fusion-ablation"))]
    crate::drift::graph::check_replay(
        g.clone(),
        crate::fusion::Rules::DriftRotaryLayout,
        "RotaryLayout",
        |exe| {
            let mut data = vec![xv.clone(), sv.clone(), cv.clone(), snv.clone()];
            let expected = [exp.clone()];
            let n = data.len();
            data.extend(expected.iter().map(|v| vec![f32::NAN; v.len()]));
            host_run(
                exe,
                &mut data,
                &(0..n).collect::<Vec<_>>(),
                &(n..n + expected.len()).collect::<Vec<_>>(),
            )?;
            for (a, b) in data[n..].iter().zip(expected) {
                assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4));
            }
            Ok(())
        },
    )?;
    assert!(
        max_abs_difference(o_rot.host_bytes()?, &exp) < 1e-4,
        "Fused RMS+RoPE mismatch"
    );

    let exec = crate::drift::graph::compile(device, &shared_views)?;
    let mut data = vec![
        xv,
        sv,
        cv.clone(),
        snv.clone(),
        vec![f32::NAN; heads * width],
        vec![f32::NAN; rotary],
        vec![f32::NAN; rotary],
    ];
    host_run(&exec, &mut data, &[0, 1, 2, 3], &[4, 5, 6])?;
    assert!(data[4].iter().zip(exp).all(|(x, y)| (x - y).abs() < 1e-4));
    assert_eq!(data[5], cv);
    assert!(data[6].iter().zip(snv).all(|(x, y)| *x == -y));
    Ok(())
}

fn check_cache_pair(run_metal: bool) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};
    let heads = 2usize;
    // Paired ScatterElements (K + V single-token FP32 cache update).
    let tokens = 4usize;
    let dim = 8usize;
    let mut gs = ir();
    gs.set_opset_import(String::new(), 29);
    let pk = gs.create_value(DataType::Float32, static_shape([1, heads, tokens, dim]));
    let pv = gs.create_value(DataType::Float32, static_shape([1, heads, tokens, dim]));
    let pos = gs.create_value(DataType::Int64, static_shape([1, 1, 1, 1]));
    let uk = gs.create_value(DataType::Float32, static_shape([1, heads, 1, dim]));
    let uv = gs.create_value(DataType::Float32, static_shape([1, heads, 1, dim]));
    for id in [pk, pv, pos, uk, uv] {
        gs.add_input(id);
    }
    let exp_shape = add_i64(&mut gs, &[1, heads as i64, 1, dim as i64]);
    let idx_exp = gs.create_value(DataType::Int64, static_shape([1, heads, 1, dim]));
    let ok = gs.create_value(DataType::Float32, static_shape([1, heads, tokens, dim]));
    let ov = gs.create_value(DataType::Float32, static_shape([1, heads, tokens, dim]));
    gs.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(pos), Some(exp_shape)],
        vec![idx_exp],
    ));
    let mut sc_k = Node::new(
        NodeId(1),
        "ScatterElements",
        vec![Some(pk), Some(idx_exp), Some(uk)],
        vec![ok],
    );
    sc_k.attributes.insert("axis".into(), Attribute::Int(2));
    gs.insert_node(sc_k);
    let mut sc_v = Node::new(
        NodeId(2),
        "ScatterElements",
        vec![Some(pv), Some(idx_exp), Some(uv)],
        vec![ov],
    );
    sc_v.attributes.insert("axis".into(), Attribute::Int(2));
    gs.insert_node(sc_v);
    gs.add_output(ok);
    gs.add_output(ov);
    if !run_metal {
        let ports = super::super::record_shader_ports(|api| {
            crate::drift::graph::prepare(api, &gs)?;
            Ok(())
        })?;
        // Both cache updates share the expanded position and one bounds status.
        assert_eq!(ports, [(5, 3)]);
        return Ok(());
    }
    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel_s = crate::drift::graph::prepare(backend.primitive_api.clone(), &gs)?;
    let pkv: Vec<f32> = (0..heads * tokens * dim).map(|i| i as f32 * 0.1).collect();
    let pvv: Vec<f32> = (0..heads * tokens * dim).map(|i| i as f32 * -0.1).collect();
    let pos_val = [2_i64];
    let ukv: Vec<f32> = (0..heads * dim).map(|i| 10.0 + i as f32).collect();
    let uvv: Vec<f32> = (0..heads * dim).map(|i| -10.0 - i as f32).collect();
    let mut out_k = vec![0.0_f32; pkv.len()];
    let mut out_v = vec![0.0_f32; pvv.len()];
    {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use nxrt_ir::DeviceId;
        let cache_shape = [1, heads, tokens, dim];
        let cache_strides = [
            (heads * tokens * dim) as i64,
            (tokens * dim) as i64,
            dim as i64,
            1_i64,
        ];
        let upd_shape = [1, heads, 1, dim];
        let upd_strides = [(heads * dim) as i64, dim as i64, dim as i64, 1_i64];
        kernel_s.execute(
            &[
                TensorView::new(
                    DevicePtr(pkv.as_ptr().cast()),
                    DataType::Float32,
                    &cache_shape,
                    &cache_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(pvv.as_ptr().cast()),
                    DataType::Float32,
                    &cache_shape,
                    &cache_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(pos_val.as_ptr().cast()),
                    DataType::Int64,
                    &[1, 1, 1, 1],
                    &[1, 1, 1, 1],
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(ukv.as_ptr().cast()),
                    DataType::Float32,
                    &upd_shape,
                    &upd_strides,
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(uvv.as_ptr().cast()),
                    DataType::Float32,
                    &upd_shape,
                    &upd_strides,
                    DeviceId::cpu(),
                ),
            ],
            &mut [
                TensorMut::new(
                    DevicePtrMut(out_k.as_mut_ptr().cast()),
                    DataType::Float32,
                    &cache_shape,
                    &cache_strides,
                    DeviceId::cpu(),
                ),
                TensorMut::new(
                    DevicePtrMut(out_v.as_mut_ptr().cast()),
                    DataType::Float32,
                    &cache_shape,
                    &cache_strides,
                    DeviceId::cpu(),
                ),
            ],
        )?;
    }
    let mut exp_k = pkv.clone();
    let mut exp_v = pvv.clone();
    for h in 0..heads {
        for j in 0..dim {
            exp_k[(h * tokens + 2) * dim + j] = ukv[h * dim + j];
            exp_v[(h * tokens + 2) * dim + j] = uvv[h * dim + j];
        }
    }
    assert_eq!(out_k, exp_k, "Paired scatter K mismatch");
    assert_eq!(out_v, exp_v, "Paired scatter V mismatch");
    Ok(())
}
