use super::*;

pub(super) fn check_ngram_hash(device: Option<&Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    // FusedNgramHash: single-token NGramLookup INT64 history shift + EOS mask + XOR + floor Mod + Add.
    let eos = 151645_i64;
    let mults = [1_000_003_i64, 2_000_003_i64, 3_000_017_i64];
    let vocab = [97_i64, 101, 103, 107, 109, 113, 127, 131];
    let offsets = [0_i64, 97, 198, 301, 408, 517, 630, 757];
    let mut g_ng = ir();
    g_ng.set_opset_import(String::new(), 29);
    let past_toks = g_ng.create_value(DataType::Int64, static_shape([1, 2]));
    let tok_ids = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
    g_ng.add_input(past_toks);
    g_ng.add_input(tok_ids);
    let add_i64 = |g: &mut nxrt_ir::Graph, vals: &[i64], dims: Vec<usize>| {
        let id = g.create_value(DataType::Int64, static_shape(dims.iter().copied()));
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(DataType::Int64, dims, bytes).into()),
        );
        id
    };
    let hist = g_ng.create_value(DataType::Int64, static_shape([1, 3]));
    let mut cat_h = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past_toks), Some(tok_ids)],
        vec![hist],
    );
    cat_h.attributes.insert("axis".into(), Attribute::Int(1));
    g_ng.insert_node(cat_h);

    let q_sh = g_ng.create_value(DataType::Int64, static_shape([2]));
    let h_sh = g_ng.create_value(DataType::Int64, static_shape([2]));
    g_ng.insert_node(Node::new(
        NodeId(1),
        "Shape",
        vec![Some(tok_ids)],
        vec![q_sh],
    ));
    g_ng.insert_node(Node::new(
        NodeId(2),
        "Shape",
        vec![Some(past_toks)],
        vec![h_sh],
    ));

    let c_neg2 = add_i64(&mut g_ng, &[-2], vec![1]);
    let c_max = add_i64(&mut g_ng, &[i64::MAX], vec![1]);
    let c_ax1 = add_i64(&mut g_ng, &[1], vec![1]);
    let pres_sl = g_ng.create_value(DataType::Int64, static_shape([1, 2]));
    let pres_out = g_ng.create_value(DataType::Int64, static_shape([1, 2]));
    g_ng.insert_node(Node::new(
        NodeId(3),
        "Slice",
        vec![Some(hist), Some(c_neg2), Some(c_max), Some(c_ax1)],
        vec![pres_sl],
    ));
    g_ng.insert_node(Node::new(
        NodeId(4),
        "Reshape",
        vec![Some(pres_sl), Some(h_sh)],
        vec![pres_out],
    ));

    let c_eos = add_i64(&mut g_ng, &[eos], vec![]);
    let mut nid = 5_u32;
    let mut shifts = vec![tok_ids];
    let mut prev_valid = None;
    for shift in 1..=2_i64 {
        let cs = add_i64(&mut g_ng, &[2 - shift], vec![1]);
        let ce = add_i64(&mut g_ng, &[-shift], vec![1]);
        let sl = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
        let pr = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
        let eq = g_ng.create_value(DataType::Bool, static_shape([1, 1]));
        let neq = g_ng.create_value(DataType::Bool, static_shape([1, 1]));
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Slice",
            vec![Some(hist), Some(cs), Some(ce), Some(c_ax1)],
            vec![sl],
        ));
        nid += 1;
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Reshape",
            vec![Some(sl), Some(q_sh)],
            vec![pr],
        ));
        nid += 1;
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Equal",
            vec![Some(pr), Some(c_eos)],
            vec![eq],
        ));
        nid += 1;
        g_ng.insert_node(Node::new(NodeId(nid), "Not", vec![Some(eq)], vec![neq]));
        nid += 1;
        let cur_v = if let Some(pv) = prev_valid {
            let av = g_ng.create_value(DataType::Bool, static_shape([1, 1]));
            g_ng.insert_node(Node::new(
                NodeId(nid),
                "And",
                vec![Some(pv), Some(neq)],
                vec![av],
            ));
            nid += 1;
            av
        } else {
            neq
        };
        let shv = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Where",
            vec![Some(cur_v), Some(pr), Some(c_eos)],
            vec![shv],
        ));
        nid += 1;
        prev_valid = Some(cur_v);
        shifts.push(shv);
    }
    let cm0 = add_i64(&mut g_ng, &[mults[0]], vec![]);
    let mut mixed = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
    g_ng.insert_node(Node::new(
        NodeId(nid),
        "Mul",
        vec![Some(shifts[0]), Some(cm0)],
        vec![mixed],
    ));
    nid += 1;
    let c_ax_neg1 = add_i64(&mut g_ng, &[-1], vec![1]);
    let mut blocks = Vec::new();
    for ord in 1..=2usize {
        let cm = add_i64(&mut g_ng, &[mults[ord]], vec![]);
        let prod = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
        let next_m = g_ng.create_value(DataType::Int64, static_shape([1, 1]));
        let unsq = g_ng.create_value(DataType::Int64, static_shape([1, 1, 1]));
        let rem = g_ng.create_value(DataType::Int64, static_shape([1, 1, 4]));
        let blk = g_ng.create_value(DataType::Int64, static_shape([1, 1, 4]));
        let cv = add_i64(&mut g_ng, &vocab[(ord - 1) * 4..ord * 4], vec![4]);
        let co = add_i64(&mut g_ng, &offsets[(ord - 1) * 4..ord * 4], vec![4]);
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Mul",
            vec![Some(shifts[ord]), Some(cm)],
            vec![prod],
        ));
        nid += 1;
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "BitwiseXor",
            vec![Some(mixed), Some(prod)],
            vec![next_m],
        ));
        nid += 1;
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Unsqueeze",
            vec![Some(next_m), Some(c_ax_neg1)],
            vec![unsq],
        ));
        nid += 1;
        let mut mn = Node::new(NodeId(nid), "Mod", vec![Some(unsq), Some(cv)], vec![rem]);
        mn.attributes.insert("fmod".into(), Attribute::Int(0));
        g_ng.insert_node(mn);
        nid += 1;
        g_ng.insert_node(Node::new(
            NodeId(nid),
            "Add",
            vec![Some(rem), Some(co)],
            vec![blk],
        ));
        nid += 1;
        mixed = next_m;
        blocks.push(Some(blk));
    }
    let idx_out = g_ng.create_value(DataType::Int64, static_shape([1, 1, 8]));
    let mut cat_i = Node::new(NodeId(nid), "Concat", blocks, vec![idx_out]);
    cat_i.attributes.insert("axis".into(), Attribute::Int(-1));
    g_ng.insert_node(cat_i);
    g_ng.add_output(pres_out);
    g_ng.add_output(idx_out);

    let cases = [
        ([100_i64, 200], 300_i64),
        ([eos, 42], 999),
        ([7, eos], -5),
        ([i64::MAX, i64::MIN + 7], i64::MAX - 5),
    ];
    let expected = |past_vals: [i64; 2], tok_val: i64| {
        let s1_ok = past_vals[1] != eos;
        let s2_ok = s1_ok && past_vals[0] != eos;
        let sh = [
            tok_val,
            if s1_ok { past_vals[1] } else { eos },
            if s2_ok { past_vals[0] } else { eos },
        ];
        let m1 = sh[0].wrapping_mul(mults[0]) ^ sh[1].wrapping_mul(mults[1]);
        let m2 = m1 ^ sh[2].wrapping_mul(mults[2]);
        (0..8)
            .map(|i| (if i < 4 { m1 } else { m2 }).rem_euclid(vocab[i]) + offsets[i])
            .collect::<Vec<_>>()
    };
    let check_compact = |graph: &nxrt_ir::Graph| -> anyhow::Result<()> {
        for (past, tok) in cases {
            assert_eq!(
                crate::drift::row_binding::compact_indices(
                    graph,
                    *graph.outputs().last().unwrap(),
                    past,
                    tok
                )?,
                expected(past, tok)
            );
        }
        Ok(())
    };
    let Some(device) = device else {
        use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
        assert_eq!(prologue_ports(&g_ng)?, [(2, 2)]);
        check_compact(&g_ng)?;
        let pass = crate::drift::graph::FuseIndex;
        for id in [c_eos, cm0, c_ax_neg1, c_neg2] {
            let mut bad = g_ng.clone();
            bad.add_input(id);
            pass.run(&mut bad, &PassContext::new())?;
            assert_eq!(bad.nodes().len(), g_ng.nodes().len());
        }
        let mut bad = g_ng.clone();
        bad.replace_input(NodeId(4), 1, Some(q_sh));
        pass.run(&mut bad, &PassContext::new())?;
        assert_eq!(bad.nodes().len(), g_ng.nodes().len());
        for visible in [true, false] {
            let mut graph = g_ng.clone();
            if !visible {
                graph.set_outputs(vec![idx_out]);
            }
            pass.run(&mut graph, &PassContext::new())?;
            assert_eq!(graph.nodes().len(), 1);
            let root = graph.nodes().keys().next().unwrap();
            let node = graph.node(root);
            assert!(crate::drift::graph::standalone_graph_op(&graph, node));
            assert_eq!(node.outputs().len(), 1 + usize::from(visible));
            check_compact(&graph)?;
            for (name, table) in [
                ("head_vocab_sizes", vec![0; 8]),
                ("head_offsets", vec![1; 7]),
                ("multipliers", vec![]),
            ] {
                let mut bad = graph.clone();
                bad.node_mut(root)
                    .attributes_mut()
                    .insert(name.into(), Attribute::Ints(table));
                assert!(!crate::drift::graph::admits_source(&bad));
            }
        }
        return Ok(());
    };
    let exec_ng = crate::drift::graph::compile(device, &g_ng)?;
    for (past_vals, tok_val) in cases {
        let mut bp = device.allocate(16, true)?;
        let mut bt = device.allocate(8, true)?;
        let mut op = device.allocate(16, true)?;
        let mut oi = device.allocate(64, true)?;
        bp.host_bytes()?.copy_from_slice(
            &past_vals
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        bt.host_bytes()?.copy_from_slice(&tok_val.to_le_bytes());
        device.execute(&[Dispatch {
            executable: &exec_ng,
            inputs: &[bp.span(0..16)?, bt.span(0..8)?],
            outputs: &[op.span(0..16)?, oi.span(0..64)?],
        }])?;
        let got_pres: Vec<i64> = op
            .host_bytes()?
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let got_idx: Vec<i64> = oi
            .host_bytes()?
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(got_pres, vec![past_vals[1], tok_val]);
        let exp_idx = expected(past_vals, tok_val);
        assert_eq!(
            got_idx, exp_idx,
            "FusedNgramHash mismatch for past={past_vals:?} tok={tok_val}"
        );
    }

    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    {
        let mut hidden = g_ng.clone();
        hidden.set_outputs(vec![idx_out]);
        nxrt_ir::graph_rewrite::OptimizationPass::run(
            &crate::drift::graph::FuseIndex,
            &mut hidden,
            &nxrt_ir::graph_rewrite::PassContext::new(),
        )?;
        let lookup = crate::drift::graph::compile(device, &hidden)?;
        let wire = crate::drift::graph::check_replay(
            g_ng,
            crate::fusion::Rules::DriftNgramHash,
            "NgramIndex",
            |exe| {
                let words = |vals: &[i64]| {
                    bank_words(
                        &vals
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>(),
                    )
                };
                for (past, tok) in cases {
                    let mut values = [words(&past), words(&[tok]), vec![0.; 4], vec![0.; 16]];
                    host_run(exe, &mut values, &[0, 1], &[2, 3])?;
                    let mut alone = [words(&past), words(&[tok]), vec![0.; 16]];
                    host_run(&lookup, &mut alone, &[0, 1], &[2])?;
                    assert!(
                        alone[2]
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(values[3].iter().map(|x| x.to_bits()))
                    );
                    for (got, want) in values[2..]
                        .iter()
                        .zip([words(&[past[1], tok]), words(&expected(past, tok))])
                    {
                        assert!(
                            got.iter()
                                .map(|x| x.to_bits())
                                .eq(want.iter().map(|x| x.to_bits()))
                        );
                    }
                }
                Ok(())
            },
        )?;
        check_compact(&wire)?;
    }
    Ok(())
}

pub(super) fn check_ngram_gate_and_residual(device: Option<&Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let (streams, width, eps) = (4usize, 16usize, 1e-6_f32);
    let flat = streams * width;
    let mut gg = ir();
    gg.set_opset_import(String::new(), 29);
    let k_raw = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let q_norm = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let vals_in = gg.create_value(DataType::Float32, static_shape([1, 1, width]));
    let hyper = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let conv_out = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let sc_k = gg.create_value(DataType::Float32, static_shape([streams, width]));
    let sc_c = gg.create_value(DataType::Float32, static_shape([streams, width]));
    let sc_0 = gg.create_value(DataType::Float32, static_shape([streams, width]));
    for id in [k_raw, q_norm, vals_in, hyper, conv_out, sc_k, sc_c, sc_0] {
        gg.add_input(id);
    }
    let add_f32 = |g: &mut nxrt_ir::Graph, v: f32| {
        let id = g.create_value(DataType::Float32, static_shape([1]));
        g.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![1], v.to_le_bytes().to_vec()).into(),
            ),
        );
        id
    };
    let sh_4d = add_i64(&mut gg, &[1, 1, streams as i64, width as i64]);
    let sh_3d = add_i64(&mut gg, &[1, 1, flat as i64]);
    let ax_neg1 = add_i64(&mut gg, &[-1]);
    let ax_neg2 = add_i64(&mut gg, &[-2]);
    let c_div = add_f32(&mut gg, (width as f32).sqrt());
    let c_flr = add_f32(&mut gg, 1e-6_f32);
    let mut id = 0_u32;
    let flat_rms = |g: &mut nxrt_ir::Graph, id: &mut u32, inp, sc| {
        let exp = g.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
        let nrm = g.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
        let out = g.create_value(DataType::Float32, static_shape([1, 1, flat]));
        g.insert_node(Node::new(
            NodeId(*id),
            "Reshape",
            vec![Some(inp), Some(sh_4d)],
            vec![exp],
        ));
        *id += 1;
        let mut rn = Node::new(
            NodeId(*id),
            "RMSNormalization",
            vec![Some(exp), Some(sc)],
            vec![nrm],
        );
        rn.attributes.insert("axis".into(), Attribute::Int(-1));
        rn.attributes
            .insert("epsilon".into(), Attribute::Float(eps));
        g.insert_node(rn);
        *id += 1;
        g.insert_node(Node::new(
            NodeId(*id),
            "Reshape",
            vec![Some(nrm), Some(sh_3d)],
            vec![out],
        ));
        *id += 1;
        out
    };
    let k_nrm = flat_rms(&mut gg, &mut id, k_raw, sc_k);
    let k4 = gg.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let q4 = gg.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    gg.insert_node(Node::new(
        NodeId(id),
        "Reshape",
        vec![Some(k_nrm), Some(sh_4d)],
        vec![k4],
    ));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Reshape",
        vec![Some(q_norm), Some(sh_4d)],
        vec![q4],
    ));
    id += 1;
    let dp = gg.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let ds = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let dd = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let sg = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let ab = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let bd = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let rt = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let sr = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let gt = gg.create_value(DataType::Float32, static_shape([1, 1, streams, 1]));
    let vu = gg.create_value(DataType::Float32, static_shape([1, 1, 1, width]));
    let r4 = gg.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let raw = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    gg.insert_node(Node::new(
        NodeId(id),
        "Mul",
        vec![Some(k4), Some(q4)],
        vec![dp],
    ));
    id += 1;
    let mut rs = Node::new(
        NodeId(id),
        "ReduceSum",
        vec![Some(dp), Some(ax_neg1)],
        vec![ds],
    );
    rs.attributes.insert("keepdims".into(), Attribute::Int(1));
    gg.insert_node(rs);
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Div",
        vec![Some(ds), Some(c_div)],
        vec![dd],
    ));
    id += 1;
    gg.insert_node(Node::new(NodeId(id), "Sign", vec![Some(dd)], vec![sg]));
    id += 1;
    gg.insert_node(Node::new(NodeId(id), "Abs", vec![Some(dd)], vec![ab]));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Max",
        vec![Some(ab), Some(c_flr)],
        vec![bd],
    ));
    id += 1;
    gg.insert_node(Node::new(NodeId(id), "Sqrt", vec![Some(bd)], vec![rt]));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Mul",
        vec![Some(rt), Some(sg)],
        vec![sr],
    ));
    id += 1;
    gg.insert_node(Node::new(NodeId(id), "Sigmoid", vec![Some(sr)], vec![gt]));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Unsqueeze",
        vec![Some(vals_in), Some(ax_neg2)],
        vec![vu],
    ));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Mul",
        vec![Some(gt), Some(vu)],
        vec![r4],
    ));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Reshape",
        vec![Some(r4), Some(sh_3d)],
        vec![raw],
    ));
    id += 1;
    let norm_c = flat_rms(&mut gg, &mut id, raw, sc_c);
    let additive = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let hyper_out = gg.create_value(DataType::Float32, static_shape([1, 1, flat]));
    gg.insert_node(Node::new(
        NodeId(id),
        "Add",
        vec![Some(raw), Some(conv_out)],
        vec![additive],
    ));
    id += 1;
    gg.insert_node(Node::new(
        NodeId(id),
        "Add",
        vec![Some(hyper), Some(additive)],
        vec![hyper_out],
    ));
    id += 1;
    let norm_0 = flat_rms(&mut gg, &mut id, hyper_out, sc_0);
    gg.add_output(norm_c);
    gg.add_output(hyper_out);
    gg.add_output(norm_0);

    let Some(device) = device else {
        // The gate writes raw and normalized values. The residual consumes
        // the raw value and writes both the sum and its normalization.
        assert_eq!(prologue_ports(&gg)?, [(5, 2), (4, 2)]);
        use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
        // The gate must keep its raw result available to the later
        // residual, even though it is not a graph output.
        let mut chain = gg.clone();
        crate::drift::graph::FuseNgram.run(&mut chain, &PassContext::new())?;
        crate::drift::graph::FuseStreamRms.run(&mut chain, &PassContext::new())?;
        chain.validate().unwrap();
        assert_eq!(chain.num_nodes(), 2);
        let gate = chain.node(chain.value(raw).producer().unwrap());
        assert_eq!(gate.op_type, "ConditionedNgramGate");
        assert_eq!(gate.outputs(), [Some(norm_c), Some(raw)]);
        assert_eq!(
            chain.node(chain.value(norm_0).producer().unwrap()).op_type,
            "ResidualAddRMS"
        );
        for parameter in [c_div, c_flr, ax_neg1, ax_neg2] {
            let mut overridable = gg.clone();
            overridable.add_input(parameter);
            crate::drift::graph::FuseNgram.run(&mut overridable, &PassContext::new())?;
            assert!(
                overridable
                    .nodes()
                    .values()
                    .all(|n| n.op_type != "ConditionedNgramGate")
            );
        }
        // Omitted axis and explicit default allowzero are equivalent. A
        // stale type annotation cannot override the actual shape operand.
        let mut defaults = gg.clone();
        defaults
            .node_mut(NodeId(id - 2))
            .attributes_mut()
            .remove("axis");
        defaults
            .node_mut(NodeId(id - 1))
            .attributes_mut()
            .insert("allowzero".into(), Attribute::Int(0));
        let mut stale = defaults.clone();
        stale.replace_input(NodeId(id - 1), 1, Some(sh_4d));
        for (mut candidate, expected) in [(defaults, true), (stale, false)] {
            crate::drift::graph::FuseStreamRms.run(&mut candidate, &PassContext::new())?;
            assert_eq!(
                candidate
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "ResidualAddRMS"),
                expected
            );
        }
        return Ok(());
    };
    let exec_g = crate::drift::graph::compile(device, &gg)?;
    let v_k: Vec<f32> = (0..flat)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.2)
        .collect();
    let v_q: Vec<f32> = (0..flat)
        .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.15)
        .collect();
    let v_v: Vec<f32> = (0..width)
        .map(|i| ((i * 3 % 13) as f32 - 6.0) * 0.25)
        .collect();
    let v_h: Vec<f32> = (0..flat)
        .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.1)
        .collect();
    let v_cv: Vec<f32> = (0..flat)
        .map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.12)
        .collect();
    let v_sk: Vec<f32> = (0..flat).map(|i| 0.5 + (i % 5) as f32 * 0.1).collect();
    let v_sc: Vec<f32> = (0..flat).map(|i| 0.6 + (i % 7) as f32 * 0.08).collect();
    let v_s0: Vec<f32> = (0..flat).map(|i| 0.7 + (i % 3) as f32 * 0.15).collect();
    let (bk, bq, bv, bh, bcv, bsk, bsc, bs0) = (
        shared(device, &v_k)?,
        shared(device, &v_q)?,
        shared(device, &v_v)?,
        shared(device, &v_h)?,
        shared(device, &v_cv)?,
        shared(device, &v_sk)?,
        shared(device, &v_sc)?,
        shared(device, &v_s0)?,
    );
    let mut o_nc = device.allocate(flat * 4, true)?;
    let mut o_ho = device.allocate(flat * 4, true)?;
    let mut o_n0 = device.allocate(flat * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_g,
        inputs: &[
            bk.span(0..flat * 4)?,
            bq.span(0..flat * 4)?,
            bv.span(0..width * 4)?,
            bh.span(0..flat * 4)?,
            bcv.span(0..flat * 4)?,
            bsk.span(0..flat * 4)?,
            bsc.span(0..flat * 4)?,
            bs0.span(0..flat * 4)?,
        ],
        outputs: &[
            o_nc.span(0..flat * 4)?,
            o_ho.span(0..flat * 4)?,
            o_n0.span(0..flat * 4)?,
        ],
    }])?;

    let mut exp_nc = vec![0.0f32; flat];
    let mut exp_ho = vec![0.0f32; flat];
    let mut exp_n0 = vec![0.0f32; flat];
    for s in 0..streams {
        let base = s * width;
        let rk = (v_k[base..base + width].iter().map(|x| x * x).sum::<f32>() / width as f32 + eps)
            .sqrt();
        let dot: f32 = (0..width)
            .map(|j| ((v_k[base + j] / rk) * v_sk[base + j]) * v_q[base + j])
            .sum();
        let sc = dot / (width as f32).sqrt();
        let sgn = if sc > 0.0 {
            1.0
        } else if sc < 0.0 {
            -1.0
        } else {
            0.0
        };
        let gate = 1.0 / (1.0 + (-(sc.abs().max(1e-6_f32).sqrt() * sgn)).exp());
        let raw_s: Vec<f32> = (0..width).map(|j| gate * v_v[j]).collect();
        let rc = (raw_s.iter().map(|x| x * x).sum::<f32>() / width as f32 + eps).sqrt();
        for j in 0..width {
            exp_nc[base + j] = (raw_s[j] / rc) * v_sc[base + j];
            exp_ho[base + j] = v_h[base + j] + (raw_s[j] + v_cv[base + j]);
        }
        let r0 = (exp_ho[base..base + width]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            / width as f32
            + eps)
            .sqrt();
        for j in 0..width {
            exp_n0[base + j] = (exp_ho[base + j] / r0) * v_s0[base + j];
        }
    }
    assert!(
        max_abs_difference(o_nc.host_bytes()?, &exp_nc) < 1e-5,
        "FusedConditionedNgramGate norm_c mismatch"
    );
    assert!(
        max_abs_difference(o_ho.host_bytes()?, &exp_ho) < 1e-5,
        "FusedResidualAddRms sum mismatch"
    );
    assert!(
        max_abs_difference(o_n0.host_bytes()?, &exp_n0) < 1e-5,
        "FusedResidualAddRms norm mismatch"
    );
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    {
        let gate_nodes: Vec<_> = (0..id - 5).map(NodeId).collect();
        let mut gate = gg.isolate_region(
            &gate_nodes,
            &[
                k_raw, q_norm, vals_in, sc_k, sc_c, sh_4d, sh_3d, ax_neg1, ax_neg2, c_div, c_flr,
            ],
            &[raw, norm_c],
        )?;
        gate.set_inputs(vec![k_raw, q_norm, vals_in, sc_k, sc_c]);
        let normalize = |v: &[f32], scale: &[f32]| {
            v.chunks_exact(width)
                .zip(scale.chunks_exact(width))
                .flat_map(|(row, scale)| {
                    let d = (row.iter().map(|x| x * x).sum::<f32>() / width as f32 + eps).sqrt();
                    row.iter().zip(scale).map(move |(x, s)| x / d * s)
                })
                .collect::<Vec<_>>()
        };
        let keys = normalize(&v_k, &v_sk);
        for local in [false, true] {
            let mut inputs = vec![
                v_k.clone(),
                v_q.clone(),
                v_v.clone(),
                v_sk.clone(),
                v_sc.clone(),
            ];
            let q = if local {
                let sq = gate.create_value(DataType::Float32, static_shape([streams, width]));
                gate.add_input(sq);
                let mut next = id;
                let normalized = flat_rms(&mut gate, &mut next, q_norm, sq);
                gate.replace_input(gate.value(q4).producer().unwrap(), 0, Some(normalized));
                inputs.push(v_s0.clone());
                normalize(&v_q, &v_s0)
            } else {
                v_q.clone()
            };
            let mut raw_ref = Vec::new();
            for (a, b) in keys.chunks_exact(width).zip(q.chunks_exact(width)) {
                let dot = a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() / (width as f32).sqrt();
                let sign = if dot == 0. { 0. } else { dot.signum() };
                let w = 1. / (1. + (-sign * dot.abs().max(1e-6).sqrt()).exp());
                raw_ref.extend(v_v.iter().map(|v| v * w));
            }
            let expected = normalize(&raw_ref, &v_sc);
            if local {
                gate.set_outputs(vec![norm_c]);
            }
            let mut wire = crate::drift::graph::check_replay(
                gate.clone(),
                crate::fusion::Rules::DriftConditionedNgramGate,
                "ConditionedNgramGate",
                |exe| {
                    let mut values = inputs.clone();
                    let n = values.len();
                    let ports: Vec<_> = (0..n).collect();
                    values.extend([vec![f32::NAN; flat], vec![f32::NAN; flat]]);
                    let outs = if local { vec![n + 1] } else { vec![n, n + 1] };
                    host_run(exe, &mut values, &ports, &outs)?;
                    if !local {
                        assert!(
                            values[n]
                                .iter()
                                .zip(&raw_ref)
                                .all(|(a, b)| (a - b).abs() < 1e-5)
                        );
                    }
                    assert!(
                        values[n + 1]
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| (a - b).abs() < 1e-5)
                    );
                    Ok(())
                },
            )?;
            let root = wire.nodes().keys().next().unwrap();
            wire.node_mut(root)
                .attributes_mut()
                .insert("divisor".into(), Attribute::Float(0.));
            assert!(!crate::drift::graph::admits_source(&wire));
        }
        let nodes: Vec<_> = (id - 5..id).map(NodeId).collect();
        let mut source = gg.isolate_region(
            &nodes,
            &[raw, conv_out, hyper, sc_0, sh_4d, sh_3d],
            &[hyper_out, norm_0],
        )?;
        source.set_inputs(vec![raw, conv_out, hyper, sc_0]);
        // Keep the two Adds in their specified order.
        let raw_values: Vec<_> = v_cv.iter().map(|v| v * 0.5).collect();
        let sums: Vec<_> = v_h
            .iter()
            .zip(&raw_values)
            .zip(&v_cv)
            .map(|((&h, &a), &b)| h + (a + b))
            .collect();
        let mut norm = sums.clone();
        for (row, scale) in norm.chunks_exact_mut(width).zip(v_s0.chunks_exact(width)) {
            let d = (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + eps).sqrt();
            for (v, s) in row.iter_mut().zip(scale) {
                *v = (*v / d) * s;
            }
        }
        for expose in [true, false] {
            if !expose {
                source.set_outputs(vec![norm_0]);
            }
            let mut wire = crate::drift::graph::check_replay(
                source.clone(),
                crate::fusion::Rules::DriftResidualAddRms,
                "ResidualAddRMS",
                |exe| {
                    let mut values = vec![
                        raw_values.clone(),
                        v_cv.clone(),
                        v_h.clone(),
                        v_s0.clone(),
                        vec![f32::NAN; flat],
                        vec![f32::NAN; flat],
                    ];
                    host_run(
                        exe,
                        &mut values,
                        &[0, 1, 2, 3],
                        if expose { &[4, 5] } else { &[5] },
                    )?;
                    if expose {
                        assert_eq!(values[4], sums);
                    }
                    assert!(
                        values[5]
                            .iter()
                            .zip(&norm)
                            .all(|(a, b)| (a - b).abs() < 1e-5)
                    );
                    Ok(())
                },
            )?;
            let id = wire.nodes().keys().next().unwrap();
            wire.node_mut(id)
                .attributes_mut()
                .insert("other_first".into(), Attribute::Int(2));
            assert!(!crate::drift::graph::admits_source(&wire));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_swish_followed_by_mul_compiles_and_matches() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 24);
    let shape = static_shape([1, 16, 64]);
    let x = graph.create_value(DataType::Float32, shape.clone());
    let y = graph.create_value(DataType::Float32, shape.clone());
    let sw = graph.create_value(DataType::Float32, shape.clone());
    let out = graph.create_value(DataType::Float32, shape);
    graph.add_input(x);
    graph.add_input(y);
    graph.insert_node(Node::new(NodeId(0), "Swish", vec![Some(x)], vec![sw]));
    graph.insert_node(Node::new(
        NodeId(1),
        "Mul",
        vec![Some(sw), Some(y)],
        vec![out],
    ));
    graph.add_output(out);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let n = 16 * 64;
    let vx: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.25).collect();
    let vy: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.15).collect();
    let expected: Vec<f32> = vx
        .iter()
        .zip(&vy)
        .map(|(&a, &b)| (a / (1.0 + (-a).exp())) * b)
        .collect();
    let bx = shared(&device, &vx)?;
    let by = shared(&device, &vy)?;
    let mut bo = device.allocate(n * 4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[bx.span(0..n * 4)?, by.span(0..n * 4)?],
        outputs: &[bo.span(0..n * 4)?],
    }])?;
    assert!(
        max_abs_difference(bo.host_bytes()?, &expected) < 1e-5,
        "Swish -> Mul linked Metal output mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_split_k_flash_decode_matches_reference() -> anyhow::Result<()> {
    // Four, two and one value groups per workgroup. Non-tile-aligned
    // splits exercise short final tiles and inactive value lanes.
    for (keys, dim) in [(260, 64), (512, 64), (516, 132), (524, 260)] {
        check_split_k_flash_decode(keys, dim)?;
    }
    Ok(())
}
