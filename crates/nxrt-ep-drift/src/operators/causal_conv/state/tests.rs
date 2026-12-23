use super::*;
use nxrt_ep_api::{ExecutionProvider, SharedWeightGroup, state_region::ConvChunk};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    Attribute, DataType::Float32, Dim, Graph, Node, NodeId, TensorData, WeightRef,
    state::ConvChainPlan, static_shape,
};
use nxrt_loader::WeightStore;
use nxrt_session::{
    DevicePreference, InferenceSession, Tensor,
    state::{ConvChain, StateConflict, StateHandle, StateProgram},
};
use std::path::PathBuf;

const ROWS: usize = 6;

fn filter(length: Option<usize>, k: usize, d: usize, bias: bool) -> (Graph, ConvRegion) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let l = length.map_or_else(|| Dim::Symbolic(g.intern_symbol("L")), Dim::Static);
    let [x, y] =
        ["x", "y"].map(|name| g.create_named_value(name, Float32, vec![2.into(), 3.into(), l]));
    let [past, next] = ["past", "next"]
        .map(|name| g.create_named_value(name, Float32, static_shape([2, 3, (k - 1) * d])));
    let w = g.create_named_value("w", Float32, static_shape([3, 1, k]));
    let b = bias.then(|| g.create_named_value("b", Float32, static_shape([3])));
    let ports = vec![Some(x), Some(w), b, Some(past)];
    g.set_inputs(ports.iter().flatten().copied().collect());
    g.set_outputs(vec![y, next]);
    let mut n = Node::new(NodeId(0), "CausalConvWithState", ports, vec![y, next]);
    n.attributes
        .insert("dilation".into(), Attribute::Int(d as i64));
    if bias {
        n.attributes
            .insert("activation".into(), Attribute::String("silu".into()));
    }
    g.insert_node(n);
    let r = ConvRegion::probe(&g, [past, next]).unwrap();
    (g, r)
}

#[test]
fn probe_checks_all_shader_ports_without_a_device() {
    for l in [None, Some(0)] {
        assert!(
            descriptor(&filter(l, 3, 2, true).1, true)
                .unwrap_err()
                .contains("fixed positive")
        );
    }
    #[cfg(target_pointer_width = "64")]
    for (l, k, d) in [
        (i32::MAX as usize / ROWS + 1, 3, 1),
        (1, 2, i32::MAX as usize / ROWS + 1),
    ] {
        assert!(
            descriptor(&filter(Some(l), k, d, false).1, true)
                .unwrap_err()
                .contains("index capacity")
        );
    }
    let (_, r) = filter(Some(5), 3, 2, true);
    assert!(descriptor(&r, false).unwrap_err().contains("shader"));
    assert_eq!(
        descriptor(&r, true).unwrap(),
        [2, 3, 5, 3, 4, 2, 1, 1, 0, 1]
    );
    assert_eq!(
        descriptor(&filter(Some(1), 1, 3, false).1, true).unwrap(),
        [2, 3, 1, 1, 0, 1, 0, 0, 0, 0]
    );
}

fn data(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 7 % 31) as f32 - 15.) / 16.).collect()
}

#[test]
fn history_borrows_dense_rows_and_packs_wrapped_rows_in_order() {
    let (_, r) = filter(Some(1), 3, 2, false);
    let history = data(ROWS * 4);
    let chunk = ConvChunk {
        input: &data(ROWS),
        weights: &data(9),
        bias: None,
    };
    let mut scratch = vec![999.; 100];
    for oldest in [0, 3, 1, 2, 0] {
        let call = ConvDispatch::bind(&r, chunk, &history, oldest).unwrap();
        assert!(std::ptr::eq(call.chunk().input, chunk.input));
        if oldest == 0 {
            assert!(std::ptr::eq(
                call.contiguous_history().unwrap(),
                history.as_slice()
            ));
        } else {
            assert!(call.contiguous_history().is_none());
            pack_history(&call, &mut scratch).unwrap();
            let mut want = history.clone();
            for row in want.chunks_exact_mut(4) {
                row.rotate_left(oldest);
            }
            assert_eq!(scratch, want);
        }
    }
}

fn metal() -> anyhow::Result<Box<dyn ExecutionProvider>> {
    let path = PathBuf::from(
        std::env::var_os(crate::BACKEND_PATH).expect("select the native Metal backend"),
    );
    // SAFETY: this explicit hardware test requires a trusted ML Drift v5 backend.
    Ok(unsafe { crate::open_provider(&path, "metal") }?)
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_typed_provider_rejects_a_backend_mismatch() {
    let path = PathBuf::from(
        std::env::var_os(crate::BACKEND_PATH).expect("select the native Metal backend"),
    );
    // SAFETY: the test library is trusted. Only the required backend differs.
    let err = unsafe { crate::open_provider(&path, "unexpected") }
        .err()
        .unwrap();
    assert!(err.to_string().contains("provides 'metal'"));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_typed_filter_matches_native_tensors_and_rejects_foreign_shapes() -> anyhow::Result<()> {
    let ep = metal()?;
    let cpu = CpuExecutionProvider::new()?;
    let selection = StateProgram::select(filter(None, 3, 2, true).1, &[ep.as_ref(), &cpu])?;
    assert_eq!(selection.declines.len(), 1);
    assert!(selection.declines[0].reason.contains("fixed positive"));
    assert_eq!(selection.program.unwrap().provider(), cpu.name());
    let compiler = ep.conv_chunk_compiler().unwrap();
    let kernel = compiler.compile(&filter(Some(5), 3, 2, true).1)?;
    let (_, foreign) = filter(Some(1), 1, 1, false);
    let foreign_chunk = ConvChunk {
        input: &data(ROWS),
        weights: &data(3),
        bias: None,
    };
    let mut wrong = ConvDispatch::bind(&foreign, foreign_chunk, &[], 0)?;
    assert!(
        kernel
            .run(&mut wrong)
            .unwrap_err()
            .to_string()
            .contains("original region")
    );
    for (l, k, d, bias) in [
        (1, 1, 3, false),
        (2, 3, 2, true),
        (13, 4, 1, false),
        (5, 1, 1, true),
    ] {
        let (g, r) = filter(Some(l), k, d, bias);
        let program = StateProgram::select(r, &[ep.as_ref()])?.program.unwrap();
        assert_eq!(program.provider(), "ml_drift");
        let mut session = InferenceSession::builder()
            .device(DevicePreference::Cpu)
            .model_graph(g, Arc::new(WeightStore::new()))
            .build()?;
        let h = (k - 1) * d;
        let x = data(ROWS * l);
        let weights = data(3 * k);
        let b = bias.then(|| data(3));
        let chunk = ConvChunk {
            input: &x,
            weights: &weights,
            bias: b.as_deref(),
        };
        let raw = data(ROWS * h);
        let signal = Tensor::from_f32(&[2, 3, l], &x)?;
        let taps = Tensor::from_f32(&[3, 1, k], &weights)?;
        let offset = b.as_ref().map(|v| Tensor::from_f32(&[3], v)).transpose()?;
        for oldest in 0..h.max(1) {
            let mut ring = raw.clone();
            for row in ring.chunks_exact_mut(h.max(1)) {
                row.rotate_right(oldest);
            }
            let history = Tensor::from_f32(&[2, 3, h], &raw)?;
            let mut inputs = vec![("x", &signal), ("w", &taps), ("past", &history)];
            if let Some(bias) = &offset {
                inputs.push(("b", bias));
            }
            let expected = session.run(&inputs)?;
            let call = ConvDispatch::bind(program.region(), chunk, &ring, oldest)?;
            let y = program.dispatch(call)?;
            let want = expected[0].to_vec_f32();
            assert_eq!(y.len(), want.len());
            for (a, b) in y.iter().zip(want) {
                assert!(
                    (a - b).abs() < 2e-6,
                    "{a} vs {b} at L={l}, K={k}, offset={oldest}"
                );
            }
            assert_eq!(
                call.history_after(l)?
                    .flatten()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
                expected[1].to_vec_f32()
            );
        }
    }
    Ok(())
}

mod probe;

fn chain_graph(width: usize, taps: &[f32]) -> (Graph, Vec<[nxrt_ir::ValueId; 2]>) {
    assert!(taps.len().is_multiple_of(3));
    let channels = taps.len() / 3;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, m, y] = ["x", "mid", "y"]
        .map(|name| g.create_named_value(name, Float32, static_shape([1, channels, width])));
    let w = g.create_named_value("w", Float32, static_shape([channels, 1, 3]));
    let bytes = taps.iter().copied().flat_map(f32::to_le_bytes).collect();
    g.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            Float32,
            vec![channels, 1, 3],
            bytes,
        ))),
    );
    let mut feedback = Vec::new();
    for (input, output, dilation) in [(x, m, 1), (m, y, 2)] {
        let [p, n] = ["past", "next"].map(|s| {
            g.create_named_value(
                format!("{s}{dilation}"),
                Float32,
                static_shape([1, channels, 2 * dilation]),
            )
        });
        let mut node = Node::new(
            NodeId(0),
            "CausalConvWithState",
            vec![Some(input), Some(w), None, Some(p)],
            vec![output, n],
        );
        node.attributes
            .insert("dilation".into(), Attribute::Int(dilation as i64));
        g.insert_node(node);
        feedback.push([p, n]);
    }
    g.set_inputs(vec![x, feedback[0][0], feedback[1][0]]);
    g.set_outputs(vec![y, feedback[0][1], feedback[1][1]]);
    (g, feedback)
}

fn chain(
    width: usize,
    ep: &dyn ExecutionProvider,
    group: &SharedWeightGroup,
) -> anyhow::Result<ConvChain> {
    let (g, feedback) = chain_graph(width, &data(9));
    let plan = ConvChainPlan::probe(&g, &feedback).unwrap();
    let chain = ConvChain::select(plan, &[ep], &WeightStore::new(), group, 36)?
        .program
        .unwrap();
    assert_eq!(chain.provider(), ep.name());
    Ok(chain)
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_typed_chain_cancels_and_resumes_between_providers() -> anyhow::Result<()> {
    let group = SharedWeightGroup::new("stream");
    let cpu = CpuExecutionProvider::new()?;
    let ep = metal()?;
    let gpu = chain(13, ep.as_ref(), &group)?;
    let single = chain(1, &cpu, &group)?;
    assert_eq!(gpu.is_fused(), crate::whole_partition_enabled());
    assert!(!single.is_fused());
    drop(ep);
    let head = StateHandle::new(single.initial(vec![data(6), data(12)])?);
    let first = head.reserve(&head.version()?)?;
    let first_step = single.stage(first.base().get(), &data(3), 1, 512)?;
    let prefix = first.publish_pinned(first_step.state)?;
    let branch = prefix.fork();
    let input = data(39);
    let cancelled = head.reserve(prefix.version())?;
    let full = gpu.stage(cancelled.base().get(), &input, 13, 512)?;
    cancelled.cancellation().cancel();
    assert_eq!(
        cancelled.publish(full.state).unwrap_err(),
        StateConflict::Cancelled
    );
    assert_eq!(&head.version()?, prefix.version());
    // The CPU oracle never sees a rejected suffix. Its one-sample outputs
    // and both independent histories must match the accepted GPU prefix.
    for cut in [0, 1, 3, 12, 13] {
        let ticket = head.reserve(prefix.version())?;
        let step = gpu.stage(ticket.base().get(), &input, cut, 512)?;
        let oracle = prefix.fork();
        let mut want = vec![0.; 3 * cut];
        for t in 0..cut {
            let x = [0, 1, 2].map(|c| input[c * 13 + t]);
            let tx = oracle.reserve(&oracle.version()?)?;
            let out = single.stage(tx.base().get(), &x, 1, 512)?;
            for c in 0..3 {
                want[c * cut + t] = out.signal[c];
            }
            tx.publish(out.state)?;
        }
        assert_eq!(step.signal, want);
        assert_eq!(step.state.histories(), oracle.pin()?.get().histories());
        if cut == 13 {
            ticket.publish(step.state)?;
        }
    }
    drop(gpu);
    let next = single.stage(head.pin()?.get(), &data(3), 1, 512)?;
    let check = chain(13, &cpu, &group)?.stage(prefix.get(), &input, 13, 512)?;
    let expected = single.stage(&check.state, &data(3), 1, 512)?;
    assert_eq!(next.signal, expected.signal);
    assert_eq!(next.state.histories(), expected.state.histories());
    assert_eq!(branch.pin()?.get().histories(), prefix.get().histories());
    Ok(())
}

#[test]
fn chain_contract_rejects_partial_bindings_and_incomplete_results() {
    use nxrt_ep_api::state_region::{
        ConvChainDispatch, ConvChainOutput, ConvOperands, StateRegion,
    };
    use nxrt_ir::state::ConvChainRegion;

    let taps = data(9);
    let (g, pairs) = chain_graph(5, &taps);
    let (proof, _) = ConvChainPlan::probe(&g, &pairs).unwrap().into_parts();
    assert_eq!(proof.nodes(), g.topological_order().unwrap());
    let x = data(15);
    let raw = data(6);
    let filtered = data(12);
    let ports = || {
        Vec::from([&raw, &filtered].map(|history| ConvOperands {
            weights: &taps,
            bias: None,
            history,
        }))
    };
    assert!(ConvChainDispatch::bind(&proof, &x, vec![], 0).is_err());
    assert!(ConvChainDispatch::bind(&proof, &x, ports(), 6).is_err());
    assert!(ConvChainDispatch::bind(&proof, &x[1..], ports(), 2).is_err());
    let mut swapped = ports();
    swapped.swap(0, 1);
    assert!(ConvChainDispatch::bind(&proof, &x, swapped, 2).is_err());
    let call = ConvChainDispatch::bind(&proof, &x, ports(), 2).unwrap();
    let mut out = ConvChainOutput {
        signal: x.clone(),
        histories: vec![raw.clone(), filtered.clone()],
    };
    ConvChainRegion::validate_completion(&call, &out).unwrap();
    out.histories.swap(0, 1);
    assert!(ConvChainRegion::validate_completion(&call, &out).is_err());
    out.histories.swap(0, 1);
    out.signal.pop();
    assert!(ConvChainRegion::validate_completion(&call, &out).is_err());
    out.signal.push(0.);
    out.histories.pop();
    assert!(ConvChainRegion::validate_completion(&call, &out).is_err());
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_typed_chain_handles_short_chunks_bias_and_empty_ports() -> anyhow::Result<()> {
    let ep = metal()?;
    let cpu = CpuExecutionProvider::new()?;
    let group = SharedWeightGroup::new("short");
    for kernels in [[1, 1, 1], [1, 3, 2], [3, 1, 3]] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let shape = static_shape([2, 3, 1]);
        let mut x = g.create_value(Float32, shape.clone());
        g.add_input(x);
        let mut pairs = Vec::new();
        let mut h = Vec::new();
        for (i, k) in kernels.into_iter().enumerate() {
            let d = i + 1;
            let width = (k - 1) * d;
            let y = g.create_value(Float32, shape.clone());
            let [p, n] = [(); 2].map(|_| g.create_value(Float32, static_shape([2, 3, width])));
            g.add_input(p);
            pairs.push([p, n]);
            h.push(data(ROWS * width));
            let mut constant = |dims: Vec<usize>| {
                let id = g.create_value(Float32, static_shape(dims.iter().copied()));
                let bytes = data(dims.iter().product())
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                g.set_initializer(
                    id,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(Float32, dims, bytes))),
                );
                id
            };
            let w = constant(vec![3, 1, k]);
            let b = (i != 1).then(|| constant(vec![3]));
            let mut node = Node::new(
                NodeId(0),
                "CausalConvWithState",
                vec![Some(x), Some(w), b, Some(p)],
                vec![y, n],
            );
            node.attributes
                .insert("dilation".into(), Attribute::Int(d as i64));
            if i == 2 {
                node.attributes
                    .insert("activation".into(), Attribute::String("silu".into()));
            }
            g.insert_node(node);
            x = y;
        }
        g.add_output(x);
        for pair in &pairs {
            g.add_output(pair[1]);
        }
        let select = |providers: &[&dyn ExecutionProvider]| {
            ConvChain::select(
                ConvChainPlan::probe(&g, &pairs).unwrap(),
                providers,
                &WeightStore::new(),
                &group,
                512,
            )
            .unwrap()
            .program
            .unwrap()
        };
        // Respect caller order even though only the second EP offers fusion.
        let host = select(&[&cpu, ep.as_ref()]);
        let gpu = select(&[ep.as_ref(), &cpu]);
        assert_eq!(host.provider(), cpu.name());
        assert_eq!(gpu.provider(), ep.name());
        assert_eq!(gpu.is_fused(), crate::whole_partition_enabled());
        let limit =
            (h.iter().map(Vec::len).sum::<usize>() + ROWS * if gpu.is_fused() { 1 } else { 2 }) * 4;
        let base = host.initial(h)?;
        let input = data(ROWS);
        assert!(gpu.stage(&base, &input, 1, limit - 1).is_err());
        for cut in [1, 0, 1] {
            let actual = gpu.stage(&base, &input, cut, limit)?;
            let expected = host.stage(&base, &input, cut, 512)?;
            assert_eq!(actual.state.histories(), expected.state.histories());
            assert_eq!(actual.signal.len(), expected.signal.len());
            for (a, b) in actual.signal.iter().zip(expected.signal) {
                assert!(
                    (a - b).abs() < 2e-6,
                    "{a} vs {b} for {kernels:?}, cut {cut}"
                );
            }
        }
    }
    Ok(())
}
