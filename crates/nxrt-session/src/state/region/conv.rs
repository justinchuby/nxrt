use super::StateProgram;
use crate::{
    DevicePreference, InferenceSession, Tensor,
    state::{StateConflict, StateHandle},
};
use nxrt_ep_api::state_region::{ConvChunk, ConvDispatch, StateRegion};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    Attribute, DataType::Float32, Dim, Graph, Node, NodeId, ValueId, state::ConvRegion,
    static_shape,
};
use std::sync::Arc;

const ROWS: usize = 4;

fn graph(
    k: usize,
    dilation: usize,
    bias: bool,
    activation: &str,
    length: Option<usize>,
) -> (Graph, [ValueId; 2]) {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let h = (k - 1) * dilation;
    let l = length.map_or_else(|| Dim::Symbolic(g.intern_symbol("length")), Dim::Static);
    let [x, y] = ["x", "y"].map(|s| g.create_named_value(s, Float32, vec![2.into(), 2.into(), l]));
    let [past, present] =
        ["past", "present"].map(|s| g.create_named_value(s, Float32, static_shape([2, 2, h])));
    let w = g.create_named_value("w", Float32, static_shape([2, 1, k]));
    let b = bias.then(|| g.create_named_value("b", Float32, static_shape([2])));
    let inputs = vec![Some(x), Some(w), b, Some(past)];
    for id in inputs.iter().flatten() {
        g.add_input(*id);
    }
    let mut node = Node::new(NodeId(0), "CausalConvWithState", inputs, vec![y, present]);
    node.attributes
        .insert("dilation".into(), Attribute::Int(dilation as i64));
    node.attributes
        .insert("activation".into(), Attribute::String(activation.into()));
    g.insert_node(node);
    g.add_output(y);
    g.add_output(present);
    (g, [past, present])
}

fn compile(g: &Graph, feedback: [ValueId; 2]) -> StateProgram<ConvRegion> {
    let region = ConvRegion::probe(g, feedback).unwrap();
    assert_eq!(region.nodes().len(), 1);
    let legacy = CpuExecutionProvider::for_ort_plugin().unwrap();
    let cpu = CpuExecutionProvider::new().unwrap();
    let selection = StateProgram::select(region, &[&legacy, &cpu]).unwrap();
    assert_eq!(selection.declines.len(), 1);
    selection.program.unwrap()
}

fn export(call: &ConvDispatch<'_>, accepted: usize) -> Vec<f32> {
    call.history_after(accepted)
        .unwrap()
        .flatten()
        .flatten()
        .copied()
        .collect()
}

// Exercise the ordinary tensor kernel independently of the ring and commit path.
fn tensor_step(
    session: &mut InferenceSession,
    chunk: ConvChunk<'_>,
    past: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let x = Tensor::from_f32(&[2, 2, chunk.input.len() / ROWS], chunk.input).unwrap();
    let w = Tensor::from_f32(&[2, 1, chunk.weights.len() / 2], chunk.weights).unwrap();
    let b = chunk.bias.map(|v| Tensor::from_f32(&[2], v).unwrap());
    let p = Tensor::from_f32(&[2, 2, past.len() / ROWS], past).unwrap();
    let mut inputs = vec![("x", &x), ("w", &w), ("past", &p)];
    if let Some(b) = &b {
        inputs.push(("b", b));
    }
    let outputs = session.run(&inputs).unwrap();
    (outputs[0].to_vec_f32(), outputs[1].to_vec_f32())
}

#[test]
fn borrowed_history_matches_tensor_execution_across_wraps_and_every_cut() {
    for (k, d, activation, bias) in [
        (3, 2, "silu", true),
        (4, 1, "none", false),
        (1, 3, "none", true),
    ] {
        let (g, ports) = graph(k, d, bias, activation, None);
        let program = compile(&g, ports);
        let mut session = InferenceSession::builder()
            .device(DevicePreference::Cpu)
            .model_graph(g, Arc::new(nxrt_loader::WeightStore::new()))
            .build()
            .unwrap();
        let h = (k - 1) * d;
        let weights = (0..k * 2)
            .map(|x| x as f32 * 0.25 - 0.5)
            .collect::<Vec<_>>();
        let mut raw = (0..ROWS * h)
            .map(|i| i as f32 * 0.125 - 0.75)
            .collect::<Vec<_>>();
        let initial = raw.clone();
        let mut stream = vec![Vec::new(); ROWS];
        let mut outputs = vec![Vec::new(); ROWS];
        let mut chronological = raw.clone();
        let mut oldest = 0;
        for length in [1, 0, 1, 3, 2, 9, 67, 1] {
            let samples = (0..ROWS * length)
                .map(|i| (i % 23) as f32 * 0.125 - 1.)
                .collect::<Vec<_>>();
            let chunk = ConvChunk {
                input: &samples,
                weights: &weights,
                bias: bias.then_some(&[0.1, -0.3]),
            };
            let call = ConvDispatch::bind(program.region(), chunk, &raw, oldest).unwrap();
            let y = program.dispatch(call).unwrap();
            for row in 0..ROWS {
                let span = row * length..(row + 1) * length;
                stream[row].extend_from_slice(&samples[span.clone()]);
                outputs[row].extend_from_slice(&y[span]);
            }
            let (expected, next) = tensor_step(&mut session, chunk, &chronological);
            assert_eq!(y.len(), expected.len());
            for (a, b) in y.iter().zip(expected) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "{a} vs {b} at L={length}, H={h}, offset={oldest}"
                );
            }
            assert_eq!(export(&call, length), next);
            for cut in 0..=length {
                let mut want = Vec::new();
                for row in 0..ROWS {
                    let mut all = chronological[row * h..(row + 1) * h].to_vec();
                    all.extend_from_slice(&samples[row * length..row * length + cut]);
                    want.extend_from_slice(&all[cut..]);
                }
                assert_eq!(export(&call, cut), want);
            }
            assert!(call.history_after(length + 1).is_err());
            // An independent caller advances its ring only after accepting.
            for t in 0..length {
                if h == 0 {
                    break;
                }
                for row in 0..ROWS {
                    raw[row * h + oldest] = samples[row * length + t];
                }
                oldest = (oldest + 1) % h;
            }
            chronological = next;
        }
        let input = stream.concat();
        let full = ConvChunk {
            input: &input,
            weights: &weights,
            bias: bias.then_some(&[0.1, -0.3]),
        };
        let (uninterrupted, final_history) = tensor_step(&mut session, full, &initial);
        assert_eq!(chronological, final_history);
        assert_eq!(outputs.concat().len(), uninterrupted.len());
        for (a, b) in outputs.into_iter().flatten().zip(uninterrupted) {
            assert!((a - b).abs() < 1e-6, "split {a} vs uninterrupted {b}");
        }
    }
}

#[test]
fn accepted_audio_and_recurrent_carry_publish_together_after_retry() {
    let (g, ports) = graph(3, 2, false, "none", None);
    let a = compile(&g, ports);
    let b = compile(&g, ports);
    drop(g);
    // A caller-owned leaky integrator depends on the accepted output rows.
    let head = StateHandle::new((vec![1.; 16], [0f32; ROWS]));
    let candidate = |call: &ConvDispatch<'_>, y: &[f32], carry: [f32; ROWS]| {
        let updated = std::array::from_fn::<_, ROWS, _>(|i| {
            y[i * 3..i * 3 + 2]
                .iter()
                .fold(carry[i], |prev, &v| 0.5 * prev + v)
        });
        (export(call, 2), updated)
    };
    let pin = head.pin().unwrap();
    let fork = pin.fork();
    let samples = [2., 3., 99.].repeat(ROWS);
    let chunk = ConvChunk {
        input: &samples,
        weights: &[1.; 6],
        bias: None,
    };
    let ticket = head.reserve(&head.version().unwrap()).unwrap();
    let call = ConvDispatch::bind(a.region(), chunk, &ticket.base().get().0, 0).unwrap();
    assert!(
        b.dispatch(call)
            .unwrap_err()
            .to_string()
            .contains("foreign binding")
    );
    let y = a.dispatch(call).unwrap();
    assert_eq!(y, [4., 5., 102.].repeat(ROWS));
    let staged = candidate(&call, &y, ticket.base().get().1);
    ticket.cancellation().cancel();
    assert_eq!(
        ticket.publish(staged).unwrap_err(),
        StateConflict::Cancelled
    );
    assert_eq!(&head.version().unwrap(), pin.version());
    let retry = head.reserve(&head.version().unwrap()).unwrap();
    let call = ConvDispatch::bind(b.region(), chunk, &retry.base().get().0, 0).unwrap();
    let y = b.dispatch(call).unwrap();
    let staged = candidate(&call, &y, retry.base().get().1);
    let committed = retry.publish_pinned(staged).unwrap();
    assert_eq!(
        *committed.get(),
        ([1., 1., 2., 3.].repeat(ROWS), [7.; ROWS])
    );
    assert_eq!(fork.pin().unwrap().get(), pin.get());
    let next = ConvChunk {
        input: &[4.; ROWS],
        ..chunk
    };
    for (state, value) in [(committed.get(), 7.), (pin.get(), 6.)] {
        let call = ConvDispatch::bind(a.region(), next, &state.0, 0).unwrap();
        assert_eq!(a.dispatch(call).unwrap(), [value; ROWS]);
    }
}

#[test]
fn unsafe_claims_decline_and_bad_bindings_or_completions_fail_closed() {
    let (mut g, ports) = graph(3, 2, false, "none", Some(1));
    assert!(ConvRegion::probe(&g, [ports[1], ports[0]]).is_none());
    let proof = ConvRegion::probe(&g, ports).unwrap();
    let legacy = CpuExecutionProvider::for_ort_plugin().unwrap();
    assert!(
        StateProgram::select(ConvRegion::probe(&g, ports).unwrap(), &[&legacy])
            .unwrap()
            .program
            .is_none()
    );
    let chunk = ConvChunk {
        input: &[0.; 4],
        weights: &[1.; 6],
        bias: None,
    };
    let history = [0.; 16];
    let bind = |x| ConvDispatch::bind(&proof, x, &history, 0);
    assert!(
        bind(ConvChunk {
            input: &[0.; 8],
            ..chunk
        })
        .is_err()
    );
    assert!(
        bind(ConvChunk {
            weights: &[0.; 5],
            ..chunk
        })
        .is_err()
    );
    assert!(
        bind(ConvChunk {
            bias: Some(&[0.; 2]),
            ..chunk
        })
        .is_err()
    );
    assert!(ConvDispatch::bind(&proof, chunk, &history[..15], 0).is_err());
    assert!(ConvDispatch::bind(&proof, chunk, &history, 4).is_err());
    let call = bind(chunk).unwrap();
    assert!(ConvRegion::validate_completion(&call, &vec![0.; 3]).is_err());
    let id = proof.nodes()[0];
    g.node_mut(id)
        .attributes_mut()
        .insert("dilation".into(), Attribute::Int(1));
    assert!(ConvRegion::probe(&g, ports).is_none());
    let (g, ports) = graph(3, 1, false, "relu", None);
    assert!(ConvRegion::probe(&g, ports).is_none());
}

#[test]
fn external_taps_and_bias_survive_mapping_drop_and_partial_setup_failure() {
    use crate::{SharedWeightGroup, state::ConvChain};
    use nxrt_ir::{WeightRef, state::ConvChainPlan};
    use nxrt_loader::WeightStore;
    use std::io::Write;

    let (mut g, ports) = graph(2, 1, true, "none", None);
    let path = std::env::temp_dir().join(format!(
        "nxrt-conv-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::File::create_new(&path).unwrap();
    file.write_all(&[0]).unwrap();
    for n in [1f32, 2., 3., 4., 5., 6.] {
        file.write_all(&n.to_le_bytes()).unwrap();
    }
    drop(file);
    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();
    let [w, b] = [g.remove_input(1), g.remove_input(1)];
    for (id, offset, length, dims) in [(w, 1, 16, vec![2, 1, 2]), (b, 17, 8, vec![2])] {
        g.set_initializer(
            id,
            WeightRef::External {
                path: path.clone(),
                offset,
                length,
                dtype: Float32,
                dims,
            },
        );
    }
    let cpu = CpuExecutionProvider::new().unwrap();
    let group = SharedWeightGroup::new("mapped");
    let select = |limit| {
        ConvChain::select(
            ConvChainPlan::probe(&g, &[ports]).unwrap(),
            &[&cpu],
            &store,
            &group,
            limit,
        )
    };
    // The taps fit and are registered, then bias admission fails.
    assert!(select(23).is_err());
    assert_eq!(group.active_session_count(), 0);
    assert_eq!(group.stats().unique_weights, 0);
    assert_eq!(group.stats().ep_weight_artifacts, 0);
    let program = select(24).unwrap().program.unwrap();
    assert_eq!(group.stats().ep_weight_artifacts, 2);
    drop((store, g));
    std::fs::remove_file(path).unwrap();
    let base = program.initial(vec![vec![1.; ROWS]]).unwrap();
    let step = program.stage(&base, &[2.; ROWS], 1, 32).unwrap();
    assert_eq!(step.signal, [10., 17., 10., 17.]);
    assert_eq!(step.state.histories(), [vec![2.; ROWS]]);
    drop(program);
    assert_eq!(group.stats().ep_weight_artifacts, 0);
}
