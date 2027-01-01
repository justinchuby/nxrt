use super::*;

#[test]
fn swiglu_router_fuses_transposed_row_gate() -> anyhow::Result<()> {
    check_swiglu_router(true, 1024, None)
}

#[test]
fn swiglu_router_fuses_direct_column_gate() -> anyhow::Result<()> {
    check_swiglu_router(false, 1024, None)?;
    check_swiglu_router(false, 1056, None)
}

fn check_swiglu_router(
    transpose: bool,
    depth: usize,
    device: Option<Device>,
) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, static_shape};
    let sw_cols = 16usize;
    let rt_cols = 16usize;
    let make_q8 = |cols: usize, seed: usize| {
        let mut packed = vec![0_u8; cols * (depth / 32) * 34];
        for (i, block) in packed.chunks_exact_mut(34).enumerate() {
            let scale = 0.0625 * (1.0 + ((i + seed) % 3) as f32 * 0.5);
            block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = ((((i * 5 + j * 3 + seed) % 15) as i8) - 7) as u8;
            }
        }
        packed
    };
    let p_gate = make_q8(sw_cols, 1);
    let p_up = make_q8(sw_cols, 3);
    let w_rt: Vec<f32> = (0..rt_cols * depth)
        .map(|i| (((i * 7 % 19) as f32) - 9.0) * 0.03)
        .collect();
    let w_sc: Vec<f32> = (0..depth)
        .map(|i| (((i * 11 % 17) as f32) - 8.0) * 0.04)
        .collect();
    let x_in: Vec<f32> = (0..depth)
        .map(|i| (((i * 13 % 23) as f32) - 11.0) * 0.05)
        .collect();

    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let wg = g.create_value(DataType::Uint8, static_shape([p_gate.len()]));
    let wu = g.create_value(DataType::Uint8, static_shape([p_up.len()]));
    let wr = g.create_value(DataType::Float32, static_shape([rt_cols, depth]));
    let ws = g.create_value(
        DataType::Float32,
        static_shape(if transpose { [1, depth] } else { [depth, 1] }),
    );
    for id in [x, wg, wu, wr, ws] {
        g.add_input(id);
    }
    let wrt = g.create_value(DataType::Float32, static_shape([depth, rt_cols]));
    let rt_out = g.create_value(DataType::Float32, static_shape([1, 1, rt_cols]));
    let sc_raw = g.create_value(DataType::Float32, static_shape([1, 1, 1]));
    let sc_sig = g.create_value(DataType::Float32, static_shape([1, 1, 1]));
    let mg = g.create_value(DataType::Float32, static_shape([1, 1, sw_cols]));
    let mu = g.create_value(DataType::Float32, static_shape([1, 1, sw_cols]));
    let sw_g = g.create_value(DataType::Float32, static_shape([1, 1, sw_cols]));
    let sw_out = g.create_value(DataType::Float32, static_shape([1, 1, sw_cols]));

    g.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(wr)], vec![wrt]));
    g.insert_node(Node::new(
        NodeId(1),
        "MatMul",
        vec![Some(x), Some(wrt)],
        vec![rt_out],
    ));
    let wst = if transpose {
        let wst = g.create_value(DataType::Float32, static_shape([depth, 1]));
        g.insert_node(Node::new(NodeId(2), "Transpose", vec![Some(ws)], vec![wst]));
        wst
    } else {
        ws
    };
    g.insert_node(Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(x), Some(wst)],
        vec![sc_raw],
    ));
    g.insert_node(Node::new(
        NodeId(4),
        "Sigmoid",
        vec![Some(sc_raw)],
        vec![sc_sig],
    ));
    let add_q8 = |g: &mut nxrt_ir::Graph, id: u32, w, out| {
        let mut n = Node::new(
            NodeId(id),
            nxrt_ir::packed_matmul::OP,
            vec![Some(x), Some(w)],
            vec![out],
        );
        n.set_domain(RUNTIME_DOMAIN);
        n.version = Some(1);
        n.attributes.insert(
            "format".into(),
            Attribute::String(nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
        );
        n.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![sw_cols as i64, depth as i64]),
        );
        g.insert_node(n);
    };
    add_q8(&mut g, 5, wg, mg);
    add_q8(&mut g, 6, wu, mu);
    if transpose {
        g.insert_node(Node::new(NodeId(7), "Swish", vec![Some(mg)], vec![sw_g]));
        g.insert_node(Node::new(
            NodeId(8),
            "Mul",
            vec![Some(sw_g), Some(mu)],
            vec![sw_out],
        ));
    } else {
        g.insert_node(Node::new(
            NodeId(8),
            "SwiGLU",
            vec![Some(mg), Some(mu)],
            vec![sw_out],
        ));
    }
    for o in [sw_out, rt_out, sc_sig] {
        g.add_output(o);
    }

    let separate = |g: &mut nxrt_ir::Graph, outputs: &[nxrt_ir::ValueId]| {
        let input = g.create_value(DataType::Float32, static_shape([1, 1, depth]));
        g.add_input(input);
        for &output in outputs {
            g.replace_input(g.value(output).producer().unwrap(), 0, Some(input));
        }
    };
    let Some(device) = device else {
        use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
        let pass = crate::drift::graph::FusePacked;
        let ctx = PassContext::new();
        let mut observed = g.clone();
        observed.add_output(mg);
        let mut integer = g.clone();
        let gate = integer.value(mg).producer().unwrap();
        let mut integer_gate = integer.node_mut(gate);
        let attrs = integer_gate.attributes_mut();
        attrs.insert(
            "activation_arithmetic".into(),
            Attribute::String("q8_0".into()),
        );
        attrs.insert("block_layout_version".into(), Attribute::Int(2));
        for mut rejected in [observed, integer] {
            pass.run(&mut rejected, &ctx)?;
            assert_eq!(rejected.nodes().len(), g.nodes().len());
            assert!(
                rejected
                    .nodes()
                    .values()
                    .all(|n| n.op_type != "PackedSwiGLU")
            );
        }
        let mut accepted = g.clone();
        // Model imports can carry the domain version without a local hint.
        let mut imported = accepted.node(gate).clone();
        imported.version = None;
        accepted.replace_node(gate, imported);
        pass.run(&mut accepted, &ctx)?;
        assert!(
            accepted
                .nodes()
                .values()
                .any(|n| n.op_type == "PackedSwiGLU")
        );
        super::super::assert_single_shader(&g)?;
        separate(&mut g, &[rt_out, sc_raw]);
        // A distinct activation prevents the triple fusion but keeps the
        // router and scalar gate paired, independent of submission order.
        let mut ports = super::super::record_shader_ports(|api| {
            let device = Device::open_device(api, 0)?;
            crate::drift::graph::compile(&device, &g)?;
            Ok(())
        })?;
        ports.sort_unstable();
        assert_eq!(ports, [(3, 1), (3, 2)]);
        return Ok(());
    };
    #[cfg(feature = "fusion-ablation")]
    let device = observe_fusions(&device)?;
    let bx = shared(&device, &x_in)?;
    let mut bwg = device.allocate(p_gate.len(), true)?;
    bwg.host_bytes()?.copy_from_slice(&p_gate);
    let mut bwu = device.allocate(p_up.len(), true)?;
    bwu.host_bytes()?.copy_from_slice(&p_up);
    let bwr = shared(&device, &w_rt)?;
    let bws = shared(&device, &w_sc)?;
    // Bind every activation edge to the same buffer. Distinct graph inputs
    // separate the branches without changing any tensor contents.
    let inputs = [
        bx.span(0..x_in.len() * 4)?,
        bwg.span(0..p_gate.len())?,
        bwu.span(0..p_up.len())?,
        bwr.span(0..w_rt.len() * 4)?,
        bws.span(0..w_sc.len() * 4)?,
        bx.span(0..x_in.len() * 4)?,
        bx.span(0..x_in.len() * 4)?,
    ];
    let run = |graph: &nxrt_ir::Graph| -> anyhow::Result<_> {
        let executable = crate::drift::graph::compile(&device, graph)?;
        let sw = device.allocate(sw_cols * 4, true)?;
        let rt = device.allocate(rt_cols * 4, true)?;
        let sc = device.allocate(4, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &inputs[..graph.inputs().len()],
            outputs: &[
                sw.span(0..sw_cols * 4)?,
                rt.span(0..rt_cols * 4)?,
                sc.span(0..4)?,
            ],
        }])?;
        Ok((sw, rt, sc))
    };
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let original = g.clone();
    let (mut o_sw, mut o_rt, mut o_sc) = run(&g)?;
    #[cfg(feature = "fusion-ablation")]
    {
        use crate::fusion::Rules;
        let counts = device.api().ablation.snapshot();
        assert_eq!(counts[&Rules::DriftSwiGluRouter].changed, 1);
        for rule in [Rules::DriftOrderedMatMuls, Rules::DriftPackedSwiGlu] {
            let member = &counts[&rule];
            assert_eq!((member.proposals, member.changed), (1, 0));
        }
    }
    // First isolate SwiGLU, leaving the two projections paired. Then
    // isolate the scalar gate as well to exercise all three schedules.
    for outputs in [&[rt_out, sc_raw][..], &[sc_raw][..]] {
        separate(&mut g, outputs);
        let (mut ref_sw, mut ref_rt, mut ref_sc) = run(&g)?;
        #[cfg(feature = "fusion-ablation")]
        {
            use crate::fusion::Rules;
            let counts = device.api().ablation.snapshot();
            assert_eq!(counts[&Rules::DriftOrderedMatMuls].changed, 1);
            assert_eq!(counts[&Rules::DriftPackedSwiGlu].changed, 3 - outputs.len());
        }
        assert_eq!(o_sw.host_bytes()?, ref_sw.host_bytes()?, "SwiGLU");
        if !transpose {
            assert_eq!(o_rt.host_bytes()?, ref_rt.host_bytes()?, "router");
            assert_eq!(o_sc.host_bytes()?, ref_sc.host_bytes()?, "gate");
        }
    }

    let ref_g = q8_reference(&p_gate, &x_in);
    let ref_u = q8_reference(&p_up, &x_in);
    let exp_sw: Vec<f32> = ref_g
        .iter()
        .zip(&ref_u)
        .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
        .collect();
    let exp_rt: Vec<f32> = (0..rt_cols)
        .map(|c| {
            (0..depth)
                .map(|k| w_rt[c * depth + k] * x_in[k])
                .sum::<f32>()
        })
        .collect();
    let sc_dot: f32 = (0..depth).map(|k| w_sc[k] * x_in[k]).sum();
    let exp_sc = [1.0f32 / (1.0 + (-sc_dot).exp())];
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    crate::drift::graph::check_replay(
        original,
        crate::fusion::Rules::DriftSwiGluRouter,
        "Q8SwiGLURouter",
        |exe| {
            let mut values = vec![
                x_in.clone(),
                bank_words(&p_gate),
                bank_words(&p_up),
                w_rt.clone(),
                w_sc.clone(),
                vec![f32::NAN; sw_cols],
                vec![f32::NAN; rt_cols],
                vec![f32::NAN],
            ];
            host_run(exe, &mut values, &[0, 1, 2, 3, 4], &[5, 6, 7])?;
            for (actual, expected) in values[5..]
                .iter()
                .zip([exp_sw.as_slice(), &exp_rt, &exp_sc])
            {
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
    assert!(
        max_abs_difference(o_sw.host_bytes()?, &exp_sw) < 1e-4,
        "Q8SwiGluRouter SwiGLU mismatch"
    );
    assert!(
        max_abs_difference(o_rt.host_bytes()?, &exp_rt) < 1e-4,
        "Q8SwiGluRouter router mismatch"
    );
    assert!(
        max_abs_difference(o_sc.host_bytes()?, &exp_sc) < 1e-5,
        "Q8SwiGluRouter scalar gate mismatch"
    );

    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_swiglu_router_and_rotary_pair() -> anyhow::Result<()> {
    check_swiglu_router(true, 1024, Some(metal_device()?))?;
    check_swiglu_router(false, 1024, Some(metal_device()?))?;
    // One extra Q8 block leaves just eight active float4 lanes on the last load.
    check_swiglu_router(false, 1056, Some(metal_device()?))?;
    check_rotary_pair(Some(metal_device()?))
}

#[test]
fn rms_rotary_fuses_query_and_key() -> anyhow::Result<()> {
    check_rotary_pair(None)
}

fn check_rotary_pair(device: Option<Device>) -> anyhow::Result<()> {
    for (width, rotary) in RMS_ROTARY_SHAPES {
        check_rotary_pair_shape(device.as_ref(), width, rotary)?;
    }
    Ok(())
}

fn check_rotary_pair_shape(
    device: Option<&Device>,
    width: usize,
    rotary: usize,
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

    // Paired Q + K RMSNorm + RoPE sharing (cos, sin).
    let (hq, hk) = (4usize, 2usize);
    let half = rotary / 2;
    let eps = 1e-5_f32;
    let mut gr = ir();
    gr.set_opset_import(String::new(), 29);
    let xq = gr.create_value(DataType::Float32, static_shape([1, 1, hq, width]));
    let xk = gr.create_value(DataType::Float32, static_shape([1, 1, hk, width]));
    let sq = gr.create_value(DataType::Float32, static_shape([1, width]));
    let sk = gr.create_value(DataType::Float32, static_shape([1, width]));
    let cos = gr.create_value(DataType::Float32, static_shape([1, 1, rotary]));
    let sin = gr.create_value(DataType::Float32, static_shape([1, 1, rotary]));
    for id in [xq, xk, sq, sk, cos, sin] {
        gr.add_input(id);
    }
    let ax_neg1 = add_i64(&mut gr, &[-1]);
    let ax_2 = add_i64(&mut gr, &[2]);
    let z0 = add_i64(&mut gr, &[0]);
    let e_rot = add_i64(&mut gr, &[rotary as i64]);
    let e_half = add_i64(&mut gr, &[half as i64]);
    let e_width = add_i64(&mut gr, &[width as i64]);
    let mut add_rms_rope = |base_id: u32, inp, sc, heads: usize| {
        let normed = gr.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
        let front = gr.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
        let tail = gr.create_value(
            DataType::Float32,
            static_shape([1, 1, heads, width - rotary]),
        );
        let first = gr.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
        let second = gr.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
        let neg_s = gr.create_value(DataType::Float32, static_shape([1, 1, heads, half]));
        let swapped = gr.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
        let cos4 = gr.create_value(DataType::Float32, static_shape([1, 1, 1, rotary]));
        let sin4 = gr.create_value(DataType::Float32, static_shape([1, 1, 1, rotary]));
        let prod = gr.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
        let cross = gr.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
        let rot = gr.create_value(DataType::Float32, static_shape([1, 1, heads, rotary]));
        let out = gr.create_value(DataType::Float32, static_shape([1, 1, heads, width]));
        let mut rn = Node::new(
            NodeId(base_id),
            "RMSNormalization",
            vec![Some(inp), Some(sc)],
            vec![normed],
        );
        rn.attributes.insert("axis".into(), Attribute::Int(-1));
        rn.attributes
            .insert("epsilon".into(), Attribute::Float(eps));
        gr.insert_node(rn);
        gr.insert_node(Node::new(
            NodeId(base_id + 1),
            "Slice",
            vec![Some(normed), Some(z0), Some(e_rot), Some(ax_neg1)],
            vec![front],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 2),
            "Slice",
            vec![Some(normed), Some(e_rot), Some(e_width), Some(ax_neg1)],
            vec![tail],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 3),
            "Slice",
            vec![Some(front), Some(z0), Some(e_half), Some(ax_neg1)],
            vec![first],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 4),
            "Slice",
            vec![Some(front), Some(e_half), Some(e_rot), Some(ax_neg1)],
            vec![second],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 5),
            "Neg",
            vec![Some(second)],
            vec![neg_s],
        ));
        let mut c1 = Node::new(
            NodeId(base_id + 6),
            "Concat",
            vec![Some(neg_s), Some(first)],
            vec![swapped],
        );
        c1.attributes.insert("axis".into(), Attribute::Int(-1));
        gr.insert_node(c1);
        gr.insert_node(Node::new(
            NodeId(base_id + 7),
            "Unsqueeze",
            vec![Some(cos), Some(ax_2)],
            vec![cos4],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 8),
            "Unsqueeze",
            vec![Some(sin), Some(ax_2)],
            vec![sin4],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 9),
            "Mul",
            vec![Some(front), Some(cos4)],
            vec![prod],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 10),
            "Mul",
            vec![Some(swapped), Some(sin4)],
            vec![cross],
        ));
        gr.insert_node(Node::new(
            NodeId(base_id + 11),
            "Add",
            vec![Some(prod), Some(cross)],
            vec![rot],
        ));
        let mut c2 = Node::new(
            NodeId(base_id + 12),
            "Concat",
            vec![Some(rot), Some(tail)],
            vec![out],
        );
        c2.attributes.insert("axis".into(), Attribute::Int(-1));
        gr.insert_node(c2);
        out
    };
    let oq = add_rms_rope(0, xq, sq, hq);
    let ok = add_rms_rope(20, xk, sk, hk);
    gr.add_output(oq);
    gr.add_output(ok);

    let Some(device) = device else {
        return super::super::assert_single_shader(&gr);
    };
    let exec_r = crate::drift::graph::compile(device, &gr)?;
    let xqv: Vec<f32> = (0..hq * width)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.2)
        .collect();
    let xkv: Vec<f32> = (0..hk * width)
        .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.2)
        .collect();
    let sqv: Vec<f32> = (0..width).map(|i| 0.5 + (i % 5) as f32 * 0.1).collect();
    let skv: Vec<f32> = (0..width).map(|i| 0.6 + (i % 7) as f32 * 0.08).collect();
    let cv: Vec<f32> = (0..rotary).map(|i| ((i as f32) * 0.19).cos()).collect();
    let snv: Vec<f32> = (0..rotary).map(|i| ((i as f32) * 0.19).sin()).collect();
    let bxq = shared(device, &xqv)?;
    let bxk = shared(device, &xkv)?;
    let bsq = shared(device, &sqv)?;
    let bsk = shared(device, &skv)?;
    let bc = shared(device, &cv)?;
    let bsn = shared(device, &snv)?;
    let mut out_q = device.allocate(hq * width * 4, true)?;
    let mut out_k = device.allocate(hk * width * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_r,
        inputs: &[
            bxq.span(0..xqv.len() * 4)?,
            bxk.span(0..xkv.len() * 4)?,
            bsq.span(0..sqv.len() * 4)?,
            bsk.span(0..skv.len() * 4)?,
            bc.span(0..cv.len() * 4)?,
            bsn.span(0..snv.len() * 4)?,
        ],
        outputs: &[
            out_q.span(0..hq * width * 4)?,
            out_k.span(0..hk * width * 4)?,
        ],
    }])?;
    let ref_rms_rope = |inp: &[f32], sc: &[f32], heads: usize| {
        let mut exp = vec![0.0f32; heads * width];
        for h in 0..heads {
            let row = &inp[h * width..(h + 1) * width];
            let rms_v = (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + eps).sqrt();
            let norm: Vec<f32> = row.iter().zip(sc).map(|(&v, &s)| (v / rms_v) * s).collect();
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
        exp
    };
    #[cfg(all(target_os = "macos", feature = "fusion-ablation"))]
    crate::drift::graph::check_replay(
        gr.clone(),
        crate::fusion::Rules::DriftRotaryRms,
        "RotaryRmsPair",
        |exe| {
            let mut data = vec![
                xqv.clone(),
                xkv.clone(),
                sqv.clone(),
                skv.clone(),
                cv.clone(),
                snv.clone(),
            ];
            let expected = [ref_rms_rope(&xqv, &sqv, hq), ref_rms_rope(&xkv, &skv, hk)];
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
        max_abs_difference(out_q.host_bytes()?, &ref_rms_rope(&xqv, &sqv, hq)) < 1e-4,
        "RotaryRmsPair Q mismatch"
    );
    assert!(
        max_abs_difference(out_k.host_bytes()?, &ref_rms_rope(&xkv, &skv, hk)) < 1e-4,
        "RotaryRmsPair K mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_grouped_shared_down() -> anyhow::Result<()> {
    let _ = metal_device()?;
    check_grouped_shared_down(true)
}

#[test]
fn grouped_shared_down_fuses_only_for_private_shared_output() -> anyhow::Result<()> {
    check_grouped_shared_down(false)
}

fn check_grouped_shared_down(run_metal: bool) -> anyhow::Result<()> {
    use nxrt_ir::{
        Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, WeightRef, dequantize_packed::Format,
        quantized_grouped::PACKED_EXPERT_MLP_OP, static_shape,
    };

    let groups = 4usize;
    let selections = 2usize;
    let k = 256usize;
    let inter = 256usize;
    let width = 16usize;
    let streams = 4usize;
    let flat = streams * width;
    let sh_k = 512usize;

    let make_q4k_bank = |n_experts: usize, rows: usize, cols: usize, seed: usize| {
        let blocks_per_row = cols / 256;
        let mut out = vec![0_u8; n_experts * rows * blocks_per_row * 144];
        for (i, blk) in out.chunks_exact_mut(144).enumerate() {
            let d = 0.0625 * (1.0 + ((i + seed) % 3) as f32 * 0.25);
            let dm = 0.03125 * (1.0 + ((i + seed) % 2) as f32 * 0.5);
            blk[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            blk[2..4].copy_from_slice(&half::f16::from_f32(dm).to_bits().to_le_bytes());
            for (j, slot) in blk[4..16].iter_mut().enumerate() {
                *slot = ((i * 3 + (j + 4) + seed) % 13) as u8;
            }
            for (j, slot) in blk[16..144].iter_mut().enumerate() {
                *slot = (((i * 5 + (j + 16) * 7 + seed) % 251) & 0xff) as u8;
            }
        }
        out
    };
    let p_gate = make_q4k_bank(groups, inter, k, 1);
    let p_up = make_q4k_bank(groups, inter, k, 2);
    let p_down = make_q4k_bank(groups, width, inter, 3);
    let mut p_sh_down = vec![0_u8; width * (sh_k / 32) * 34];
    for (i, blk) in p_sh_down.chunks_exact_mut(34).enumerate() {
        let sc = 0.0625 * (1.0 + (i % 3) as f32 * 0.5);
        blk[..2].copy_from_slice(&half::f16::from_f32(sc).to_bits().to_le_bytes());
        for (j, q) in blk[2..].iter_mut().enumerate() {
            *q = ((((i * 5 + j * 3) % 15) as i8) - 7) as u8;
        }
    }

    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let orig = g.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let wb_gates = g.create_value(DataType::Float32, static_shape([1, 1, streams]));
    let x_moe = g.create_value(DataType::Float32, static_shape([1, k]));
    let w_gate = g.create_value(DataType::Uint8, static_shape([p_gate.len()]));
    let w_up = g.create_value(DataType::Uint8, static_shape([p_up.len()]));
    let w_down = g.create_value(DataType::Uint8, static_shape([p_down.len()]));
    let routes = g.create_value(DataType::Int64, static_shape([1, selections]));
    let coeffs = g.create_value(DataType::Float32, static_shape([1, selections]));
    let x_sh = g.create_value(DataType::Float32, static_shape([1, 1, sh_k]));
    let w_sh = g.create_value(DataType::Uint8, static_shape([p_sh_down.len()]));
    let sc_gate = g.create_value(DataType::Float32, static_shape([1, 1, 1]));
    for id in [
        orig, wb_gates, x_moe, w_gate, w_up, w_down, routes, coeffs, x_sh, w_sh, sc_gate,
    ] {
        g.add_input(id);
    }

    let sh_3d = {
        let id = g.create_value(DataType::Int64, static_shape([3]));
        let bytes: Vec<u8> = [1_i64, 1, width as i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![3],
                bytes,
            ))),
        );
        id
    };

    let moe_2d = g.create_value(DataType::Float32, static_shape([1, width]));
    let moe_3d = g.create_value(DataType::Float32, static_shape([1, 1, width]));
    let sh_mm = g.create_value(DataType::Float32, static_shape([1, 1, width]));
    let sh_out = g.create_value(DataType::Float32, static_shape([1, 1, width]));
    let wb_out = g.create_value(DataType::Float32, static_shape([1, 1, flat]));

    let mut pg = Node::new(
        NodeId(0),
        PACKED_EXPERT_MLP_OP,
        vec![
            Some(x_moe),
            Some(w_gate),
            Some(routes),
            Some(w_up),
            Some(w_down),
            Some(coeffs),
        ],
        vec![moe_2d],
    );
    pg.set_domain(RUNTIME_DOMAIN);
    pg.version = Some(1);
    pg.attributes.insert(
        "format".into(),
        Attribute::String(Format::Q4K.name().into()),
    );
    pg.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![groups as i64, inter as i64, k as i64]),
    );
    pg.attributes.insert(
        "up_format".into(),
        Attribute::String(Format::Q4K.name().into()),
    );
    pg.attributes.insert(
        "down_format".into(),
        Attribute::String(Format::Q4K.name().into()),
    );
    pg.attributes.insert(
        "down_shape".into(),
        Attribute::Ints(vec![groups as i64, width as i64, inter as i64]),
    );
    pg.attributes.insert(
        "mixture_selections".into(),
        Attribute::Int(selections as i64),
    );
    g.insert_node(pg);
    g.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(moe_2d), Some(sh_3d)],
        vec![moe_3d],
    ));

    let mut sh_proj = Node::new(
        NodeId(2),
        nxrt_ir::packed_matmul::OP,
        vec![Some(x_sh), Some(w_sh)],
        vec![sh_mm],
    );
    sh_proj.set_domain(RUNTIME_DOMAIN);
    sh_proj.version = Some(1);
    sh_proj.attributes.insert(
        "format".into(),
        Attribute::String(Format::Q8_0.name().into()),
    );
    sh_proj.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![width as i64, sh_k as i64]),
    );
    g.insert_node(sh_proj);
    g.insert_node(Node::new(
        NodeId(3),
        "Mul",
        vec![Some(sh_mm), Some(sc_gate)],
        vec![sh_out],
    ));

    g.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
    let mut wb = Node::new(
        NodeId(4),
        crate::drift::stream_writeback::OP,
        vec![Some(orig), Some(moe_3d), Some(wb_gates), Some(sh_out)],
        vec![wb_out],
    );
    wb.set_domain(crate::drift::DRIFT_DOMAIN);
    wb.version = Some(1);
    wb.attributes.insert("order".into(), Attribute::Int(1));
    g.insert_node(wb);
    g.add_output(wb_out);

    let mut g_ref = g.clone();
    g_ref.add_output(sh_out);
    if !run_metal {
        let ports = |graph: &nxrt_ir::Graph| {
            super::super::record_shader_ports(|api| {
                crate::drift::graph::prepare(api, graph)?;
                Ok(())
            })
        };
        // Three shared inputs move into the down shader, leaving only
        // the combined block, residual and gates for writeback.
        let mut fused = ports(&g)?;
        let mut separate = ports(&g_ref)?;
        fused.sort_unstable();
        separate.sort_unstable();
        assert_eq!(fused, [(1, 2), (3, 1), (4, 1), (7, 1)]);
        assert_eq!(separate, [(1, 2), (3, 1), (4, 1), (4, 1), (4, 1)]);
        // Two expert float4 slots plus the shared result. Insufficient
        // storage must decline the compound before it takes either input.
        let mut limited = super::super::record_shader_ports_with_limits::<96, 47>(|api| {
            crate::drift::graph::prepare(api, &g)?;
            Ok(())
        })?;
        limited.sort_unstable();
        assert_eq!(limited, separate);
        let mut exact = super::super::record_shader_ports_with_limits::<64, 48>(|api| {
            crate::drift::graph::prepare(api, &g)?;
            Ok(())
        })?;
        exact.sort_unstable();
        assert_eq!(exact, fused);
        return Ok(());
    }

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;

    let orig_v: Vec<f32> = (0..flat)
        .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.2)
        .collect();
    let wb_gates_v = [0.25_f32, 0.5, 0.75, 1.0];
    let x_moe_v: Vec<f32> = (0..k).map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.05).collect();
    let routes_v = [1_i64, 3];
    let coeffs_v = [0.6_f32, 0.4];
    let x_sh_v: Vec<f32> = (0..sh_k)
        .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.05)
        .collect();
    let sc_gate_v = [0.75_f32];
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let g = crate::drift::graph::replay::planned_with_inputs(
        g,
        "SharedDown",
        &[
            &float_bytes(&orig_v),
            &float_bytes(&wb_gates_v),
            &float_bytes(&x_moe_v),
            &p_gate,
            &p_up,
            &p_down,
            &routes_v
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
            &float_bytes(&coeffs_v),
            &float_bytes(&x_sh_v),
            &p_sh_down,
            &float_bytes(&sc_gate_v),
        ],
    )?;
    #[cfg(feature = "fusion-ablation")]
    {
        // No public source remains to recover the missing shader resources.
        let mut limited = backend.primitive_api.clone();
        limited.test_workgroup_limit = 47;
        let err = crate::drift::graph::prepare(limited, &g)
            .err()
            .expect("reject undersized private SharedDown replay");
        assert!(err.to_string().contains("bytes=47"), "{err}");
    }

    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &g)?;
    let mut actual = vec![0.0_f32; flat];

    let kernel_ref = crate::drift::graph::prepare(backend.primitive_api.clone(), &g_ref)?;
    let mut expected = vec![0.0_f32; flat];
    let mut ref_sh_out = vec![0.0_f32; width];

    {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use nxrt_ir::DeviceId;
        let s_flat = [1, 1, flat];
        let st_flat = [flat as i64, flat as i64, 1];
        let s_str = [1, 1, streams];
        let st_str = [streams as i64, streams as i64, 1];
        let s_x = [1, k];
        let st_x = [k as i64, 1];
        let s_pg = [p_gate.len()];
        let s_pu = [p_up.len()];
        let s_pd = [p_down.len()];
        let s_sel = [1, selections];
        let st_sel = [selections as i64, 1];
        let s_shx = [1, 1, sh_k];
        let st_shx = [sh_k as i64, sh_k as i64, 1];
        let s_shw = [p_sh_down.len()];
        let s_w = [1, 1, width];
        let st_w = [width as i64, width as i64, 1];
        let views = [
            TensorView::new(
                DevicePtr(orig_v.as_ptr().cast()),
                DataType::Float32,
                &s_flat,
                &st_flat,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(wb_gates_v.as_ptr().cast()),
                DataType::Float32,
                &s_str,
                &st_str,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(x_moe_v.as_ptr().cast()),
                DataType::Float32,
                &s_x,
                &st_x,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(p_gate.as_ptr().cast()),
                DataType::Uint8,
                &s_pg,
                &[1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(p_up.as_ptr().cast()),
                DataType::Uint8,
                &s_pu,
                &[1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(p_down.as_ptr().cast()),
                DataType::Uint8,
                &s_pd,
                &[1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(routes_v.as_ptr().cast()),
                DataType::Int64,
                &s_sel,
                &st_sel,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(coeffs_v.as_ptr().cast()),
                DataType::Float32,
                &s_sel,
                &st_sel,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(x_sh_v.as_ptr().cast()),
                DataType::Float32,
                &s_shx,
                &st_shx,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(p_sh_down.as_ptr().cast()),
                DataType::Uint8,
                &s_shw,
                &[1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(sc_gate_v.as_ptr().cast()),
                DataType::Float32,
                &[1, 1, 1],
                &[1, 1, 1],
                DeviceId::cpu(),
            ),
        ];
        kernel.execute(
            &views,
            &mut [TensorMut::new(
                DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float32,
                &s_flat,
                &st_flat,
                DeviceId::cpu(),
            )],
        )?;
        kernel_ref.execute(
            &views,
            &mut [
                TensorMut::new(
                    DevicePtrMut(expected.as_mut_ptr().cast()),
                    DataType::Float32,
                    &s_flat,
                    &st_flat,
                    DeviceId::cpu(),
                ),
                TensorMut::new(
                    DevicePtrMut(ref_sh_out.as_mut_ptr().cast()),
                    DataType::Float32,
                    &s_w,
                    &st_w,
                    DeviceId::cpu(),
                ),
            ],
        )?;
    }
    let max_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "Fused grouped_shared_down mismatch vs unfused reference: max_diff={max_diff}"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_sliced_permuted_gated_rms() -> anyhow::Result<()> {
    check_sliced_permuted_gated_rms(true, Some(metal_device()?))?;
    check_sliced_permuted_gated_rms(false, Some(metal_device()?))
}

#[test]
fn sliced_gated_rms_fuses_both_head_views() -> anyhow::Result<()> {
    check_sliced_permuted_gated_rms(true, None)?;
    check_sliced_permuted_gated_rms(false, None)
}
