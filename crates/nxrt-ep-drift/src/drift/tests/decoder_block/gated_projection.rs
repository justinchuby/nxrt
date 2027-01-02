use super::*;

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_q4_0_swiglu_and_scalar_gate() -> anyhow::Result<()> {
    // Eleven blocks exercise half-aligned rows. Eighteen columns leave a tail
    // slice while keeping the full input word aligned.
    use nxrt_ir::dequantize_packed::Format::{Q4_0, Q8_0};
    check_packed_swiglu([Q4_0; 2], 352, 18, Some(metal_device()?))?;
    // A mismatched pair must remain two independent projections.
    check_packed_swiglu([Q4_0, Q8_0], 352, 18, Some(metal_device()?))
}

#[test]
fn q8_fuses_swiglu_and_scalar_gate() -> anyhow::Result<()> {
    check_packed_swiglu([nxrt_ir::dequantize_packed::Format::Q8_0; 2], 512, 12, None)
}

#[test]
fn q4_0_fuses_swiglu_with_tail_columns() -> anyhow::Result<()> {
    check_packed_swiglu([nxrt_ir::dequantize_packed::Format::Q4_0; 2], 352, 18, None)
}

#[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
pub(super) fn bank_words(bytes: &[u8]) -> Vec<f32> {
    assert!(bytes.len().is_multiple_of(4));
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
        .collect()
}

pub(super) fn check_packed_swiglu(
    [format, up_format]: [nxrt_ir::dequantize_packed::Format; 2],
    depth: usize,
    hidden: usize,
    device: Option<Device>,
) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    use nxrt_ir::dequantize_packed::Format;
    let out_cols = 10usize;
    let make_packed = |codec: Format, cols: usize, seed: usize| {
        let (block_len, block_bytes) = codec.block();
        let mut packed = vec![0_u8; cols * (depth / block_len) * block_bytes];
        for (i, block) in packed.chunks_exact_mut(block_bytes).enumerate() {
            let scale = 0.0625 * (1.0 + ((i + seed) % 3) as f32 * 0.5);
            block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = ((((i * 5 + j * 3 + seed) % 15) as i8) - 7) as u8;
            }
        }
        packed
    };
    let p_gate = make_packed(format, hidden, 1);
    let p_up = make_packed(up_format, hidden, 2);
    let p_down = make_packed(format, out_cols, 3);

    // Swish(x @ gate.T) * (x @ up.T)
    let mut g_swiglu = ir();
    g_swiglu.set_opset_import(String::new(), 29);
    let x = g_swiglu.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let wg = g_swiglu.create_value(DataType::Uint8, static_shape([p_gate.len()]));
    let wu = g_swiglu.create_value(DataType::Uint8, static_shape([p_up.len()]));
    let dg = g_swiglu.create_value(DataType::Float32, static_shape([hidden, depth]));
    let du = g_swiglu.create_value(DataType::Float32, static_shape([hidden, depth]));
    let tg = g_swiglu.create_value(DataType::Float32, static_shape([depth, hidden]));
    let tu = g_swiglu.create_value(DataType::Float32, static_shape([depth, hidden]));
    let mg = g_swiglu.create_value(DataType::Float32, static_shape([1, 1, hidden]));
    let mu = g_swiglu.create_value(DataType::Float32, static_shape([1, 1, hidden]));
    let sw = g_swiglu.create_value(DataType::Float32, static_shape([1, 1, hidden]));
    let y = g_swiglu.create_value(DataType::Float32, static_shape([1, 1, hidden]));
    for id in [x, wg, wu] {
        g_swiglu.add_input(id);
    }
    g_swiglu.add_output(y);
    let add_deq = |g: &mut nxrt_ir::Graph, id: u32, inp, out, cols, codec: Format| {
        let mut n = Node::new(NodeId(id), "DequantizePacked", vec![Some(inp)], vec![out]);
        n.attributes
            .insert("format".into(), Attribute::String(codec.name().into()));
        n.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![cols as i64, depth as i64]),
        );
        g.insert_node(n);
    };
    add_deq(&mut g_swiglu, 0, wg, dg, hidden, format);
    add_deq(&mut g_swiglu, 1, wu, du, hidden, up_format);
    g_swiglu.insert_node(Node::new(NodeId(2), "Transpose", vec![Some(dg)], vec![tg]));
    g_swiglu.insert_node(Node::new(NodeId(3), "Transpose", vec![Some(du)], vec![tu]));
    g_swiglu.insert_node(Node::new(
        NodeId(4),
        "MatMul",
        vec![Some(x), Some(tg)],
        vec![mg],
    ));
    g_swiglu.insert_node(Node::new(
        NodeId(5),
        "MatMul",
        vec![Some(x), Some(tu)],
        vec![mu],
    ));
    g_swiglu.insert_node(Node::new(NodeId(6), "Swish", vec![Some(mg)], vec![sw]));
    g_swiglu.insert_node(Node::new(
        NodeId(7),
        "Mul",
        vec![Some(sw), Some(mu)],
        vec![y],
    ));

    // Scalar gates fuse only for Q8. Q4 must keep the standalone product.
    let mut g_gate = ir();
    g_gate.set_opset_import(String::new(), 29);
    let x2 = g_gate.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let wd = g_gate.create_value(DataType::Uint8, static_shape([p_down.len()]));
    let sc = g_gate.create_value(DataType::Float32, static_shape([1, 1, 1]));
    let dd = g_gate.create_value(DataType::Float32, static_shape([out_cols, depth]));
    let td = g_gate.create_value(DataType::Float32, static_shape([depth, out_cols]));
    let md = g_gate.create_value(DataType::Float32, static_shape([1, 1, out_cols]));
    let y2 = g_gate.create_value(DataType::Float32, static_shape([1, 1, out_cols]));
    for id in [x2, wd, sc] {
        g_gate.add_input(id);
    }
    g_gate.add_output(y2);
    add_deq(&mut g_gate, 0, wd, dd, out_cols, format);
    g_gate.insert_node(Node::new(NodeId(1), "Transpose", vec![Some(dd)], vec![td]));
    g_gate.insert_node(Node::new(
        NodeId(2),
        "MatMul",
        vec![Some(x2), Some(td)],
        vec![md],
    ));
    g_gate.insert_node(Node::new(
        NodeId(3),
        "Mul",
        vec![Some(md), Some(sc)],
        vec![y2],
    ));
    let Some(device) = device else {
        super::super::assert_single_shader(&g_swiglu)?;
        if format == Format::Q8_0 {
            super::super::assert_single_shader(&g_gate)?;
        }
        return Ok(());
    };
    let exec_swiglu = crate::drift::graph::compile(&device, &g_swiglu)?;
    let input: Vec<f32> = (0..depth)
        .map(|i| ((i * 11 % 23) as f32 - 11.0) / 64.0)
        .collect();
    let act = shared(&device, &input)?;
    let mut wg_buf = device.allocate(p_gate.len(), true)?;
    wg_buf.host_bytes()?.copy_from_slice(&p_gate);
    let mut wu_buf = device.allocate(p_up.len(), true)?;
    wu_buf.host_bytes()?.copy_from_slice(&p_up);
    let mut out_swiglu = device.allocate(hidden * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_swiglu,
        inputs: &[
            act.span(0..input.len() * 4)?,
            wg_buf.span(0..p_gate.len())?,
            wu_buf.span(0..p_up.len())?,
        ],
        outputs: &[out_swiglu.span(0..hidden * 4)?],
    }])?;
    let reference = |codec, packed: &[u8], cols| -> anyhow::Result<Vec<f32>> {
        let mut weights = vec![0.0; cols * depth];
        nxrt_quantization::dequantize_gguf_rows(codec, packed, cols, depth, &mut weights)?;
        Ok(weights
            .chunks_exact(depth)
            .map(|row| row.iter().zip(&input).map(|(a, b)| a * b).sum())
            .collect())
    };
    let ref_g = reference(format, &p_gate, hidden)?;
    let ref_u = reference(up_format, &p_up, hidden)?;
    let exp_swiglu: Vec<f32> = ref_g
        .iter()
        .zip(&ref_u)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    assert!(
        max_abs_difference(out_swiglu.host_bytes()?, &exp_swiglu) < 1e-4,
        "{format:?}/{up_format:?} SwiGLU pair mismatch"
    );

    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    if format == up_format {
        let mut wire = crate::drift::graph::check_replay(
            g_swiglu,
            crate::fusion::Rules::DriftPackedSwiGlu,
            "PackedSwiGLU",
            |exe| {
                let mut values = vec![
                    input.clone(),
                    bank_words(&p_gate),
                    bank_words(&p_up),
                    vec![f32::NAN; hidden],
                ];
                host_run(exe, &mut values, &[0, 1, 2], &[3])?;
                assert!(
                    values[3]
                        .iter()
                        .zip(&exp_swiglu)
                        .all(|(a, b)| (a - b).abs() < 1e-4)
                );
                Ok(())
            },
        )?;
        // A valid codec with a mismatched byte length must also fail.
        let id = wire.nodes().keys().next().unwrap();
        wire.node_mut(id).attributes_mut().insert(
            "bits".into(),
            Attribute::Int(if format == Format::Q8_0 { 4 } else { 8 }),
        );
        assert!(!crate::drift::graph::admits_source(&wire));
    }

    let exec_gate = crate::drift::graph::compile(&device, &g_gate)?;
    let mut wd_buf = device.allocate(p_down.len(), true)?;
    wd_buf.host_bytes()?.copy_from_slice(&p_down);
    let scalar_val = 0.625f32;
    let sc_buf = shared(&device, &[scalar_val])?;
    let mut out_gate = device.allocate(out_cols * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_gate,
        inputs: &[
            act.span(0..input.len() * 4)?,
            wd_buf.span(0..p_down.len())?,
            sc_buf.span(0..4)?,
        ],
        outputs: &[out_gate.span(0..out_cols * 4)?],
    }])?;
    let exp_gate: Vec<f32> = reference(format, &p_down, out_cols)?
        .into_iter()
        .map(|v| v * scalar_val)
        .collect();
    assert!(
        max_abs_difference(out_gate.host_bytes()?, &exp_gate) < 1e-4,
        "{format:?} scalar gate mismatch"
    );
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    if format == Format::Q8_0 {
        crate::drift::graph::check_replay(
            g_gate,
            crate::fusion::Rules::DriftQ8ScalarGate,
            "Q8GatedProjection",
            |exe| {
                let mut values = vec![
                    input.clone(),
                    bank_words(&p_down),
                    vec![scalar_val],
                    vec![f32::NAN; out_cols],
                ];
                host_run(exe, &mut values, &[0, 1, 2], &[3])?;
                assert!(
                    values[3]
                        .iter()
                        .zip(&exp_gate)
                        .all(|(a, b)| (a - b).abs() < 1e-4)
                );
                Ok(())
            },
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_q8_split_gate_and_kv_pair() -> anyhow::Result<()> {
    check_q8_split_gate_and_kv_pair(Some(metal_device()?))
}

#[test]
fn q8_fuses_split_gate_with_kv_pair() -> anyhow::Result<()> {
    check_q8_split_gate_and_kv_pair(None)
}

pub(super) fn channel_add(
    g: &mut nxrt_ir::Graph,
    base: nxrt_ir::ValueId,
    reverse: bool,
) -> nxrt_ir::ValueId {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};
    let shape = g.value(base).shape().to_vec();
    let width = shape.last().unwrap().as_static().unwrap();
    let c = g.create_value(DataType::Float32, static_shape([width]));
    g.add_input(c);
    let result = g.create_value(DataType::Float32, shape);
    let mut inputs = vec![Some(base), Some(c)];
    if reverse {
        inputs.reverse();
    }
    g.insert_node(Node::new(NodeId(0), "Add", inputs, vec![result]));
    result
}

fn check_q8_split_gate_and_kv_pair(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, WeightRef, static_shape};

    let depth = 512usize;
    let groups = 2usize;
    let half_width = 8usize;
    let total_q_cols = groups * 2 * half_width;
    let kv_cols = 16usize;
    let make_packed = |cols: usize, k: usize, seed: usize| {
        let mut packed = vec![0_u8; cols * (k / 32) * 34];
        for (i, block) in packed.chunks_exact_mut(34).enumerate() {
            let scale = 0.0625 * (1.0 + ((i + seed) % 3) as f32 * 0.5);
            block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = ((((i * 7 + j * 5 + seed) % 15) as i8) - 7) as u8;
            }
        }
        packed
    };
    let p_q = make_packed(total_q_cols, depth, 5);
    let p_k = make_packed(kv_cols, depth, 7);
    let p_v = make_packed(kv_cols, depth, 11);
    let input: Vec<f32> = (0..depth)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) / 64.0)
        .collect();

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
    let add_packed_mm = |g: &mut nxrt_ir::Graph, id: u32, act, w, out, cols, k| {
        let mut n = Node::new(
            NodeId(id),
            nxrt_ir::packed_matmul::OP,
            vec![Some(act), Some(w)],
            vec![out],
        );
        n.set_domain(RUNTIME_DOMAIN);
        n.version = Some(1);
        n.attributes.insert(
            "format".into(),
            Attribute::String(nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
        );
        n.attributes
            .insert("shape".into(), Attribute::Ints(vec![cols as i64, k as i64]));
        g.insert_node(n);
    };

    // Combined graph exercising Q8SplitGate (Q+gate split + flat sigmoid) and Q8KvPair (K+V pair).
    let mut g = ir();
    g.set_opset_import(String::new(), 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let wq = g.create_value(DataType::Uint8, static_shape([p_q.len()]));
    let wk = g.create_value(DataType::Uint8, static_shape([p_k.len()]));
    let wv = g.create_value(DataType::Uint8, static_shape([p_v.len()]));
    for id in [x, wq] {
        g.add_input(id);
    }

    let mq = g.create_value(DataType::Float32, static_shape([1, 1, total_q_cols]));
    let rq = g.create_value(
        DataType::Float32,
        static_shape([1, 1, groups, 2 * half_width]),
    );
    let q_out = g.create_value(DataType::Float32, static_shape([1, 1, groups, half_width]));
    let gate_s = g.create_value(DataType::Float32, static_shape([1, 1, groups, half_width]));
    let gate_flat = g.create_value(DataType::Float32, static_shape([1, 1, groups * half_width]));
    let gate_sig = g.create_value(DataType::Float32, static_shape([1, 1, groups * half_width]));
    let shape_4d = add_i64(&mut g, &[1, 1, groups as i64, (2 * half_width) as i64]);
    let s0_starts = add_i64(&mut g, &[0]);
    let s0_ends = add_i64(&mut g, &[half_width as i64]);
    let s1_starts = add_i64(&mut g, &[half_width as i64]);
    let s1_ends = add_i64(&mut g, &[(2 * half_width) as i64]);
    let slice_axes = g.create_value(DataType::Int64, static_shape([1]));
    let mut literal = Node::new(NodeId(100), "Constant", vec![], vec![slice_axes]);
    literal
        .attributes
        .insert("value_ints".into(), Attribute::Ints(vec![-1]));
    g.insert_node(literal);
    let shape_flat = add_i64(&mut g, &[1, 1, (groups * half_width) as i64]);
    add_packed_mm(&mut g, 0, x, wq, mq, total_q_cols, depth);
    g.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(mq), Some(shape_4d)],
        vec![rq],
    ));
    g.insert_node(Node::new(
        NodeId(2),
        "Slice",
        vec![Some(rq), Some(s0_starts), Some(s0_ends), Some(slice_axes)],
        vec![q_out],
    ));
    g.insert_node(Node::new(
        NodeId(3),
        "Slice",
        vec![Some(rq), Some(s1_starts), Some(s1_ends), Some(slice_axes)],
        vec![gate_s],
    ));
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let split = {
        let mut split = g.clone();
        split.add_output(gate_s);
        split.add_output(q_out);
        split
    };
    g.insert_node(Node::new(
        NodeId(4),
        "Reshape",
        vec![Some(gate_s), Some(shape_flat)],
        vec![gate_flat],
    ));
    g.insert_node(Node::new(
        NodeId(5),
        "Sigmoid",
        vec![Some(gate_flat)],
        vec![gate_sig],
    ));

    g.add_input(wk);
    g.add_input(wv);
    let k_out = g.create_value(DataType::Float32, static_shape([1, 1, kv_cols]));
    let v_out = g.create_value(DataType::Float32, static_shape([1, 1, kv_cols]));
    add_packed_mm(&mut g, 6, x, wk, k_out, kv_cols, depth);
    add_packed_mm(&mut g, 7, x, wv, v_out, kv_cols, depth);
    let k_sum = channel_add(&mut g, k_out, false);
    let v_sum = channel_add(&mut g, v_out, true);
    for out in [q_out, gate_sig, k_sum, v_sum] {
        g.add_output(out);
    }

    let Some(device) = device else {
        use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
        let pass = crate::drift::graph::FuseSplit;
        for (value, slot, param) in [
            (rq, 1, shape_flat),
            (q_out, 2, s1_ends),
            (gate_s, 3, s0_starts),
        ] {
            let mut malformed = g.clone();
            malformed.replace_input(g.value(value).producer().unwrap(), slot, Some(param));
            pass.run(&mut malformed, &PassContext::new())?;
            assert!(
                malformed
                    .nodes()
                    .values()
                    .all(|n| n.op_type != "Q8SplitGate")
            );
        }
        // Splitting Q/gate and K/V into two shaders would still pass numerical parity.
        return super::super::assert_single_shader(&g);
    };
    #[cfg(feature = "fusion-ablation")]
    let device = observe_fusions(&device)?;
    let exec = crate::drift::graph::compile(&device, &g)?;
    #[cfg(feature = "fusion-ablation")]
    {
        use crate::fusion::Rules;
        let counts = device.api().ablation.snapshot();
        assert_eq!(counts[&Rules::DriftQkv].changed, 1);
        let split = &counts[&Rules::DriftQ8SplitGate];
        assert_eq!((split.proposals, split.changed), (1, 0));
        let member = &counts[&Rules::DriftParallelPacked];
        assert_eq!((member.proposals, member.changed), (1, 0));
    }
    let act = shared(&device, &input)?;
    let mut wq_buf = device.allocate(p_q.len(), true)?;
    wq_buf.host_bytes()?.copy_from_slice(&p_q);
    let mut wk_buf = device.allocate(p_k.len(), true)?;
    wk_buf.host_bytes()?.copy_from_slice(&p_k);
    let mut wv_buf = device.allocate(p_v.len(), true)?;
    wv_buf.host_bytes()?.copy_from_slice(&p_v);
    let ck: Vec<_> = (0..kv_cols).map(|i| i as f32 * 0.25).collect();
    let cv = vec![-0.5; kv_cols];
    let bk = shared(&device, &ck)?;
    let bv = shared(&device, &cv)?;
    let q_bytes = groups * half_width * 4;
    let kv_bytes = kv_cols * 4;
    let mut out_q = device.allocate(q_bytes, true)?;
    let mut out_g = device.allocate(q_bytes, true)?;
    let mut out_k = device.allocate(kv_bytes, true)?;
    let mut out_v = device.allocate(kv_bytes, true)?;
    device.execute(&[Dispatch {
        executable: &exec,
        inputs: &[
            act.span(0..input.len() * 4)?,
            wq_buf.span(0..p_q.len())?,
            wk_buf.span(0..p_k.len())?,
            wv_buf.span(0..p_v.len())?,
            bk.span(0..kv_bytes)?,
            bv.span(0..kv_bytes)?,
        ],
        outputs: &[
            out_q.span(0..q_bytes)?,
            out_g.span(0..q_bytes)?,
            out_k.span(0..kv_bytes)?,
            out_v.span(0..kv_bytes)?,
        ],
    }])?;

    let ref_q_full = q8_reference(&p_q, &input);
    let mut exp_q = Vec::with_capacity(groups * half_width);
    let mut exp_g = Vec::with_capacity(groups * half_width);
    for grp in 0..groups {
        let base = grp * 2 * half_width;
        exp_q.extend_from_slice(&ref_q_full[base..base + half_width]);
        for &v in &ref_q_full[base + half_width..base + 2 * half_width] {
            exp_g.push(1.0 / (1.0 + (-v).exp()));
        }
    }
    let exp_k: Vec<_> = q8_reference(&p_k, &input)
        .into_iter()
        .zip(&ck)
        .map(|(v, b)| v + b)
        .collect();
    let exp_v: Vec<_> = q8_reference(&p_v, &input)
        .into_iter()
        .zip(&cv)
        .map(|(v, b)| v + b)
        .collect();
    assert!(
        max_abs_difference(out_q.host_bytes()?, &exp_q) < 1e-4,
        "Q8SplitGate Q output mismatch"
    );
    assert!(
        max_abs_difference(out_g.host_bytes()?, &exp_g) < 1e-4,
        "Q8SplitGate sigmoid gate mismatch"
    );
    assert!(
        max_abs_difference(out_k.host_bytes()?, &exp_k) < 1e-4,
        "Q8KvPair K output mismatch"
    );
    assert!(
        max_abs_difference(out_v.host_bytes()?, &exp_v) < 1e-4,
        "Q8KvPair V output mismatch"
    );
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    {
        use crate::fusion::Rules;
        let blank = || vec![f32::NAN; groups * half_width];
        let raw_gate: Vec<_> = ref_q_full
            .chunks_exact(2 * half_width)
            .flat_map(|r| r[half_width..].iter().copied())
            .collect();
        let mut wire = crate::drift::graph::check_replay(
            split,
            Rules::DriftQ8SplitGate,
            "Q8SplitGate",
            |exe| {
                let mut values = vec![input.clone(), bank_words(&p_q), blank(), blank()];
                host_run(exe, &mut values, &[0, 1], &[2, 3])?;
                for (actual, expected) in values[2..].iter().zip([&raw_gate, &exp_q]) {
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
        let id = wire.nodes().keys().next().unwrap();
        wire.node_mut(id)
            .attributes_mut()
            .insert("groups".into(), Attribute::Int(3));
        assert!(!crate::drift::graph::admits_source(&wire));
        let mut wire =
            crate::drift::graph::check_replay(g, Rules::DriftQkv, "Q8QKVGatedProjection", |exe| {
                let mut values = vec![
                    input.clone(),
                    bank_words(&p_q),
                    bank_words(&p_k),
                    bank_words(&p_v),
                    ck.clone(),
                    cv.clone(),
                    blank(),
                    blank(),
                    vec![f32::NAN; kv_cols],
                    vec![f32::NAN; kv_cols],
                ];
                host_run(exe, &mut values, &[0, 1, 2, 3, 4, 5], &[6, 7, 8, 9])?;
                for (actual, expected) in values[6..].iter().zip([&exp_q, &exp_g, &exp_k, &exp_v]) {
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| (a - b).abs() < 1e-4)
                    );
                }
                Ok(())
            })?;
        let id = wire.nodes().keys().next().unwrap();
        wire.node_mut(id)
            .attributes_mut()
            .insert("sigmoid".into(), Attribute::Int(2));
        assert!(!crate::drift::graph::admits_source(&wire));
    }
    // Check the standalone pair too. Exposing one raw product must
    // preserve it without disabling the other bank's bias.
    let mut pair = ir();
    pair.set_opset_import(String::new(), 29);
    pair.set_opset_import(RUNTIME_DOMAIN, 1);
    let ax = pair.create_value(DataType::Float32, static_shape([1, depth]));
    pair.add_input(ax);
    let mut bases = vec![];
    for (index, len) in [p_k.len(), p_v.len()].into_iter().enumerate() {
        let w = pair.create_value(DataType::Uint8, static_shape([len]));
        pair.add_input(w);
        let base = pair.create_value(DataType::Float32, static_shape([1, kv_cols]));
        add_packed_mm(&mut pair, index as u32, ax, w, base, kv_cols, depth);
        let y = channel_add(&mut pair, base, index == 1);
        pair.add_output(y);
        bases.push(base);
    }
    let mut raw = device.allocate(kv_bytes, true)?;
    for exposed in [false, true] {
        if exposed {
            pair.add_output(bases[0]);
        }
        let exec = crate::drift::graph::compile(&device, &pair)?;
        let mut outputs = vec![out_k.span(0..kv_bytes)?, out_v.span(0..kv_bytes)?];
        if exposed {
            outputs.push(raw.span(0..kv_bytes)?);
        }
        device.execute(&[Dispatch {
            executable: &exec,
            inputs: &[
                act.span(0..depth * 4)?,
                wk_buf.span(0..p_k.len())?,
                bk.span(0..kv_bytes)?,
                wv_buf.span(0..p_v.len())?,
                bv.span(0..kv_bytes)?,
            ],
            outputs: &outputs,
        }])?;
        assert!(max_abs_difference(out_k.host_bytes()?, &exp_k) < 1e-4);
        assert!(max_abs_difference(out_v.host_bytes()?, &exp_v) < 1e-4);
        if exposed {
            assert!(max_abs_difference(raw.host_bytes()?, &q8_reference(&p_k, &input)) < 1e-4);
        }
    }
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    {
        // The raw K product is public. Only V may absorb its bias. Its
        // schema slot can move ahead of K without changing graph outputs.
        let mut wire = crate::drift::graph::check_replay(
            pair,
            crate::fusion::Rules::DriftParallelPacked,
            "Q8ProjectionPair",
            |exe| {
                let mut values = vec![
                    input.clone(),
                    bank_words(&p_k),
                    ck.clone(),
                    bank_words(&p_v),
                    cv.clone(),
                    vec![f32::NAN; kv_cols],
                    vec![f32::NAN; kv_cols],
                    vec![f32::NAN; kv_cols],
                ];
                host_run(exe, &mut values, &[0, 1, 2, 3, 4], &[5, 6, 7])?;
                for (actual, expected) in
                    values[5..]
                        .iter()
                        .zip([&exp_k, &exp_v, &q8_reference(&p_k, &input)])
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
        let (id, n) = wire
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "Q8ProjectionPair")
            .unwrap();
        assert_eq!(n.inputs().len(), 4);
        assert_eq!(n.outputs()[1], Some(wire.outputs()[2]));
        let wrong = wire.inputs()[0];
        wire.replace_input(id, 3, Some(wrong));
        assert!(!crate::drift::graph::admits_source(&wire));
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_writeback_grouped_rms_and_q8_input_gate() -> anyhow::Result<()> {
    let device = metal_device()?;
    check_writeback_grouped_rms(Some(&device))?;
    check_q8_input_gate(Some(&device))
}

#[test]
fn stream_writeback_fuses_grouped_rms_with_both_outputs() -> anyhow::Result<()> {
    check_writeback_grouped_rms(None)
}

#[test]
fn q8_fuses_vector_input_gate_after_head_views() -> anyhow::Result<()> {
    check_q8_input_gate(None)
}

fn check_writeback_grouped_rms(device: Option<&Device>) -> anyhow::Result<()> {
    for width in [16, 516, 2044, 2048] {
        check_writeback_width(device, width)?;
    }
    Ok(())
}

fn check_writeback_width(device: Option<&Device>, width: usize) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let streams = 4usize;
    let flat = streams * width;
    let eps = 1e-5_f32;

    let mut g_wb = ir();
    g_wb.set_opset_import(String::new(), 29);
    g_wb.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
    let orig = g_wb.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let blk = g_wb.create_value(DataType::Float32, static_shape([1, 1, width]));
    let gates = g_wb.create_value(DataType::Float32, static_shape([1, 1, streams]));
    let scale_flat = g_wb.create_value(DataType::Float32, static_shape([1, 1, flat]));
    for id in [orig, blk, gates, scale_flat] {
        g_wb.add_input(id);
    }
    let wb_out = g_wb.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let wb_exp = g_wb.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let scale_exp = g_wb.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let rms_exp = g_wb.create_value(DataType::Float32, static_shape([1, 1, streams, width]));
    let rms_flat = g_wb.create_value(DataType::Float32, static_shape([1, 1, flat]));
    let sh_grouped = add_i64(&mut g_wb, &[1, 1, streams as i64, width as i64]);
    let sh_flat = add_i64(&mut g_wb, &[1, 1, flat as i64]);

    let mut wb_node = Node::new(
        NodeId(0),
        crate::drift::stream_writeback::OP,
        vec![Some(orig), Some(blk), Some(gates)],
        vec![wb_out],
    );
    wb_node.set_domain(crate::drift::DRIFT_DOMAIN);
    wb_node.version = Some(1);
    wb_node.attributes.insert("order".into(), Attribute::Int(1));
    g_wb.insert_node(wb_node);
    g_wb.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(wb_out), Some(sh_grouped)],
        vec![wb_exp],
    ));
    g_wb.insert_node(Node::new(
        NodeId(2),
        "Reshape",
        vec![Some(scale_flat), Some(sh_grouped)],
        vec![scale_exp],
    ));
    let mut rms_node = Node::new(
        NodeId(3),
        "RMSNormalization",
        vec![Some(wb_exp), Some(scale_exp)],
        vec![rms_exp],
    );
    rms_node
        .attributes
        .insert("axis".into(), Attribute::Int(-1));
    rms_node
        .attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    g_wb.insert_node(rms_node);
    g_wb.insert_node(Node::new(
        NodeId(4),
        "Reshape",
        vec![Some(rms_exp), Some(sh_flat)],
        vec![rms_flat],
    ));
    g_wb.add_output(wb_out);
    g_wb.add_output(rms_flat);

    let Some(device) = device else {
        return super::super::assert_single_shader(&g_wb);
    };
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let g_wb = crate::drift::graph::replay::planned(g_wb, "Writeback")?;
    let exec_wb = crate::drift::graph::compile(device, &g_wb)?;
    let orig_v: Vec<f32> = (0..flat)
        .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.25)
        .collect();
    let blk_v: Vec<f32> = (0..width)
        .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.2)
        .collect();
    let gates_v = [0.25_f32, 0.5, 0.75, 1.25];
    let scale_v: Vec<f32> = (0..flat).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let b_orig = shared(device, &orig_v)?;
    let b_blk = shared(device, &blk_v)?;
    let b_gates = shared(device, &gates_v)?;
    let b_scale = shared(device, &scale_v)?;
    let mut out_raw = device.allocate(flat * 4, true)?;
    let mut out_rms = device.allocate(flat * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_wb,
        inputs: &[
            b_orig.span(0..flat * 4)?,
            b_blk.span(0..width * 4)?,
            b_gates.span(0..streams * 4)?,
            b_scale.span(0..flat * 4)?,
        ],
        outputs: &[out_raw.span(0..flat * 4)?, out_rms.span(0..flat * 4)?],
    }])?;

    let mut exp_raw = vec![0.0f32; flat];
    let mut exp_rms = vec![0.0f32; flat];
    for (s, &gs) in gates_v.iter().enumerate() {
        let mut sq = 0.0f32;
        for (j, &bj) in blk_v.iter().enumerate() {
            let idx = s * width + j;
            let v = orig_v[idx] + gs * bj;
            exp_raw[idx] = v;
            sq += v * v;
        }
        let rms = (sq / width as f32 + eps).sqrt();
        for j in 0..width {
            let idx = s * width + j;
            exp_rms[idx] = (exp_raw[idx] / rms) * scale_v[idx];
        }
    }
    assert!(
        max_abs_difference(out_raw.host_bytes()?, &exp_raw) < 1e-4,
        "Fused writeback raw output mismatch"
    );
    assert!(
        max_abs_difference(out_rms.host_bytes()?, &exp_rms) < 1e-4,
        "Fused writeback grouped RMS output mismatch"
    );

    Ok(())
}

fn check_q8_input_gate(device: Option<&Device>) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, RUNTIME_DOMAIN, static_shape};
    // Q8VectorInputGate: Transpose([0,2,1,3]) -> Reshape -> Mul(gate) -> PackedMatMul(Q8_0).
    let heads = 4usize;
    let head_w = 128usize;
    let depth = heads * head_w;
    let out_cols = 16usize;
    let mut packed = vec![0_u8; out_cols * (depth / 32) * 34];
    for (i, block) in packed.chunks_exact_mut(34).enumerate() {
        let scale = 0.0625 * (1.0 + (i % 3) as f32 * 0.5);
        block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
        for (j, q) in block[2..].iter_mut().enumerate() {
            *q = ((((i * 5 + j * 3) % 15) as i8) - 7) as u8;
        }
    }
    let mut g_ig = ir();
    g_ig.set_opset_import(String::new(), 29);
    g_ig.set_opset_import(RUNTIME_DOMAIN, 1);
    let attn = g_ig.create_value(DataType::Float32, static_shape([1, heads, 1, head_w]));
    let gate_in = g_ig.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let w_in = g_ig.create_value(DataType::Uint8, static_shape([packed.len()]));
    for id in [attn, gate_in, w_in] {
        g_ig.add_input(id);
    }
    let tr = g_ig.create_value(DataType::Float32, static_shape([1, 1, heads, head_w]));
    let flat_x = g_ig.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let mul_x = g_ig.create_value(DataType::Float32, static_shape([1, 1, depth]));
    let proj_y = g_ig.create_value(DataType::Float32, static_shape([1, 1, out_cols]));
    let sh_d = add_i64(&mut g_ig, &[1, 1, depth as i64]);
    let mut tr_node = Node::new(NodeId(0), "Transpose", vec![Some(attn)], vec![tr]);
    tr_node
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
    g_ig.insert_node(tr_node);
    g_ig.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(tr), Some(sh_d)],
        vec![flat_x],
    ));
    g_ig.insert_node(Node::new(
        NodeId(2),
        "Mul",
        vec![Some(flat_x), Some(gate_in)],
        vec![mul_x],
    ));
    let mut mm = Node::new(
        NodeId(3),
        nxrt_ir::packed_matmul::OP,
        vec![Some(mul_x), Some(w_in)],
        vec![proj_y],
    );
    mm.set_domain(RUNTIME_DOMAIN);
    mm.version = Some(1);
    mm.attributes.insert(
        "format".into(),
        Attribute::String(nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
    );
    mm.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![out_cols as i64, depth as i64]),
    );
    g_ig.insert_node(mm);
    g_ig.add_output(proj_y);

    let Some(device) = device else {
        use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
        let mut observed = g_ig.clone();
        observed.add_output(mul_x);
        crate::drift::graph::FuseQ8Gate.run(&mut observed, &PassContext::new())?;
        assert!(
            observed
                .nodes()
                .values()
                .all(|n| n.op_type != "Q8GatedProjection")
        );
        // A shape tensor disagreeing with the declared view cannot disappear.
        let mut inconsistent = g_ig.clone();
        let wrong = add_i64(&mut inconsistent, &[1, 2, depth as i64 / 2]);
        inconsistent.replace_input(
            inconsistent.value(flat_x).producer().unwrap(),
            1,
            Some(wrong),
        );
        crate::drift::graph::FuseQ8Gate.run(&mut inconsistent, &PassContext::new())?;
        assert!(
            inconsistent
                .nodes()
                .values()
                .any(|n| n.op_type == "Reshape")
        );
        return super::super::assert_single_shader(&g_ig);
    };
    let exec_ig = crate::drift::graph::compile(device, &g_ig)?;
    let attn_v: Vec<f32> = (0..depth)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) / 32.0)
        .collect();
    let gate_vec: Vec<f32> = (0..depth).map(|i| 0.2 + (i % 13) as f32 * 0.05).collect();
    let b_attn = shared(device, &attn_v)?;
    let b_gate = shared(device, &gate_vec)?;
    let mut b_w = device.allocate(packed.len(), true)?;
    b_w.host_bytes()?.copy_from_slice(&packed);
    let mut out_ig = device.allocate(out_cols * 4, true)?;
    device.execute(&[Dispatch {
        executable: &exec_ig,
        inputs: &[
            b_attn.span(0..depth * 4)?,
            b_gate.span(0..depth * 4)?,
            b_w.span(0..packed.len())?,
        ],
        outputs: &[out_ig.span(0..out_cols * 4)?],
    }])?;
    let gated_in: Vec<f32> = attn_v.iter().zip(&gate_vec).map(|(&a, &g)| a * g).collect();
    let exp_ig = q8_reference(&packed, &gated_in);
    assert!(
        max_abs_difference(out_ig.host_bytes()?, &exp_ig) < 1e-4,
        "Q8VectorInputGate projection mismatch"
    );
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    {
        let mut wire = crate::drift::graph::check_replay(
            g_ig,
            crate::fusion::Rules::DriftQ8VectorGate,
            "Q8GatedProjection",
            |exe| {
                let mut values = vec![
                    attn_v.clone(),
                    gate_vec.clone(),
                    bank_words(&packed),
                    vec![f32::NAN; out_cols],
                ];
                host_run(exe, &mut values, &[0, 1, 2], &[3])?;
                assert!(
                    values[3]
                        .iter()
                        .zip(&exp_ig)
                        .all(|(a, b)| (a - b).abs() < 1e-4)
                );
                Ok(())
            },
        )?;
        let id = wire.nodes().keys().next().unwrap();
        wire.node_mut(id)
            .attributes_mut()
            .insert("input_gate".into(), Attribute::Int(0));
        assert!(!crate::drift::graph::admits_source(&wire));
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_q8_half_pair_and_la_gated_rms() -> anyhow::Result<()> {
    check_la_gated_rms(Some(metal_device()?))?;
    check_q8_half_pair(Some(metal_device()?))
}
