//! The same two causal filters run with explicit tensors and transactional
//! feedback. Keep model policy and the numerical oracle outside the session.
use super::*;
use nxrt_session::{
    PluginExecutionProvider, SharedWeightGroup,
    plugin_interop::{NativePluginSpec, PluginPlacement, is_plugin_fused_node},
    state::{
        FeedbackSession, GraphStateBinding, StateConflict, StateDecision, StateExtent, StateHandle,
        TensorSlot, TensorState, TensorStateSpec, WriteOutcome,
    },
};
use std::time::Instant;

const CHANNELS: usize = 32;
const CHUNK: usize = 128;
const PORTS: [GraphStateBinding<'static>; 2] = [
    GraphStateBinding {
        slot: "raw",
        input: "raw_in",
        output: "raw_out",
    },
    GraphStateBinding {
        slot: "filtered",
        input: "filtered_in",
        output: "filtered_out",
    },
];

fn graph(width: usize) -> Graph {
    let mut g = builder();
    let mut signal = g
        .input(
            "chunk",
            DataType::Float32,
            vec![1.into(), CHANNELS.into(), width.into()],
        )
        .unwrap();
    let mut updates = Vec::new();
    for (port, dilation) in PORTS.iter().zip([1, 2]) {
        let history = g
            .tensor_conv_history_input(
                names(port.slot, port.input, port.output),
                ConvHistorySpec {
                    batch: 1.into(),
                    channels: nz(CHANNELS),
                    kernel: nz(3),
                    dilation: nz(dilation),
                    dtype: DataType::Float32,
                },
            )
            .unwrap();
        let mut op = g.ops();
        let taps = constant(
            &mut op,
            &[CHANNELS, 1, 3],
            &[0.25, -0.5, 1.].repeat(CHANNELS),
        );
        let (output, next) = op
            .causal_conv(&signal, &history, &taps, None, ShortConvActivation::None)
            .unwrap();
        updates.push((history, next));
        signal = output;
    }
    g.output("signal", &signal).unwrap();
    for (old, new) in updates {
        g.tensor_conv_history_output(&old, &new).unwrap();
    }
    let (graph, groups) = g.finish_component().unwrap().into_parts();
    assert_eq!(groups.len(), 2);
    assert_eq!(graph.opset_imports().len(), 1);
    assert_eq!(graph.opset_import(""), Some(29));
    graph
}

fn session_for(group: &SharedWeightGroup, width: usize, metal: bool) -> InferenceSession {
    let builder = InferenceSession::builder()
        .model_graph(graph(width), Arc::new(WeightStore::new()))
        .weight_sharing_group(group);
    let builder = if metal {
        let path = std::env::var_os("NXRT_TEST_PLUGIN_PATH")
            .expect("set NXRT_TEST_PLUGIN_PATH to the trusted Drift plugin");
        let spec = NativePluginSpec::host(
            path.into(),
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            PluginPlacement::Exclusive,
        )
        .unwrap();
        let cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
        builder.execution_provider(Arc::new(
            PluginExecutionProvider::new(spec, Arc::new(cpu)).unwrap(),
        ))
    } else {
        builder.device(DevicePreference::Cpu)
    };
    let session = builder.build().unwrap();
    if metal {
        let nodes = session.graph().nodes();
        assert!(
            !nodes.is_empty() && nodes.values().all(is_plugin_fused_node),
            "expected the entire filter on the plugin, got {nodes:?}"
        );
    }
    session
}

fn schema(group: &SharedWeightGroup) -> TensorStateSpec {
    TensorStateSpec::new(
        group,
        PORTS
            .iter()
            .zip([2, 4])
            .map(|(port, width)| TensorSlot {
                name: port.slot.into(),
                dtype: DataType::Float32,
                shape: [1, CHANNELS, width].map(StateExtent::Fixed).into(),
            })
            .collect(),
    )
    .unwrap()
}

fn empty() -> [Tensor; 2] {
    [2, 4].map(|n| float(&[1, CHANNELS, n], &vec![0.; CHANNELS * n]))
}

fn start(spec: &TensorStateSpec) -> StateHandle<TensorState> {
    spec.start(PORTS.iter().map(|p| p.slot).zip(empty()).collect())
        .unwrap()
}

fn chunk(width: usize, i: usize) -> Tensor {
    let data: Vec<_> = (0..CHANNELS * width)
        .map(|j| ((j * 13 + i * 7) % 31) as f32 - 15.)
        .collect();
    float(&[1, CHANNELS, width], &data)
}

// March sample by sample, independent of the graph's chunking and layout.
#[derive(Clone, Default)]
struct Reference {
    raw: [[f32; 2]; CHANNELS],
    filtered: [[f32; 4]; CHANNELS],
}

impl Reference {
    fn apply(&mut self, input: &Tensor) -> Vec<f32> {
        let mut samples = input.to_vec_f32();
        for (c, channel) in samples.chunks_exact_mut(input.shape[2]).enumerate() {
            let a = &mut self.raw[c];
            let b = &mut self.filtered[c];
            for x in channel {
                let y = a[0] * 0.25 - a[1] * 0.5 + *x;
                *a = [a[1], *x];
                *x = b[0] * 0.25 - b[2] * 0.5 + y;
                b.rotate_left(1);
                b[3] = y;
            }
        }
        samples
    }

    fn check(&self, [raw, filtered]: [&Tensor; 2]) {
        assert_eq!(raw.shape.as_slice(), [1, CHANNELS, 2]);
        assert_eq!(filtered.shape.as_slice(), [1, CHANNELS, 4]);
        assert_eq!(raw.to_vec_f32(), self.raw.as_flattened());
        assert_eq!(filtered.to_vec_f32(), self.filtered.as_flattened());
    }

    fn check_state(&self, state: &TensorState) {
        self.check(PORTS.map(|p| state.get(p.slot).unwrap()));
    }
}

fn advance(
    session: &mut FeedbackSession,
    head: &StateHandle<TensorState>,
    x: &Tensor,
    reference: &mut Reference,
) {
    let ticket = head.reserve(&head.version().unwrap()).unwrap();
    let step = session.run(ticket, &[("chunk", x)]).unwrap();
    assert_eq!(step.outputs.len(), 1);
    assert_eq!(step.outputs[0].shape, x.shape);
    assert_eq!(step.outputs[0].to_vec_f32(), reference.apply(x));
    reference.check_state(step.state.get());
}

fn handoff(metal: bool) {
    let group = SharedWeightGroup::new("audio");
    let spec = schema(&group);
    let head = start(&spec);
    let empty = head.pin().unwrap();
    let mut reference = Reference::default();
    let bind = |width, device| {
        session_for(&group, width, device)
            .bind_state(&spec, &PORTS)
            .unwrap()
    };
    let mut host = bind(1, false);
    advance(&mut host, &head, &chunk(1, 0), &mut reference);
    drop(host);
    let prefix = head.pin().unwrap();
    let branch = prefix.fork();
    let original = reference.clone();
    let mut sibling = reference.clone();
    let mut filter = bind(CHUNK, metal);
    let ticket = head.reserve(prefix.version()).unwrap();
    let cancel = ticket.cancellation();
    let rejected = chunk(CHUNK, 1);
    #[allow(
        clippy::result_large_err,
        reason = "callback must return nxrt_session::Result"
    )]
    let result = filter.run_with_decision(ticket, &[("chunk", &rejected)], |outputs| {
        let mut candidate = reference.clone();
        assert_eq!(outputs[0].to_vec_f32(), candidate.apply(&rejected));
        candidate.check([&outputs[1], &outputs[2]]);
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        Ok(StateDecision::Publish)
    });
    assert!(matches!(
        result,
        Err(nxrt_session::SessionError::StateConflict(
            StateConflict::Cancelled
        ))
    ));
    assert_eq!(head.version().unwrap(), *prefix.version());
    reference.check_state(head.pin().unwrap().get());
    advance(&mut filter, &head, &chunk(CHUNK, 2), &mut reference);
    advance(&mut filter, &branch, &rejected, &mut sibling);
    drop(filter);
    let mut step = bind(1, metal);
    for i in 3..9 {
        advance(&mut step, &head, &chunk(1, i), &mut reference);
        advance(&mut step, &branch, &chunk(1, i + 1), &mut sibling);
    }
    // End the first stream. A live device executor may still cache the
    // sibling's previous outputs when the reset lineage starts again.
    let finished = head.pin().unwrap();
    head.reserve(finished.version())
        .unwrap()
        .restore(&empty)
        .unwrap();
    let mut restarted = Reference::default();
    advance(&mut step, &head, &chunk(1, 9), &mut restarted);
    drop(step);
    let mut host = bind(1, false);
    advance(&mut host, &head, &chunk(1, 10), &mut restarted);
    advance(&mut host, &branch, &chunk(1, 11), &mut sibling);
    reference.check_state(finished.get());
    original.check_state(prefix.get());
}

#[test]
fn host_stream_handoff() {
    handoff(false);
}

#[test]
#[ignore = "requires the trusted Drift Metal plugin"]
fn metal_stream_handoff() {
    handoff(true);
}

// Run each comparison in a fresh process to isolate process high-water marks.
// Validation and input generation are outside the measured step in both paths.
fn measure(metal: bool, feedback: bool) {
    let before = Instant::now();
    let group = SharedWeightGroup::new("audio");
    let session = session_for(&group, CHUNK, metal);
    let mut reference = Reference::default();
    let mut times = Vec::new();
    let mut record = |i: usize, ns: u128| {
        if i == 0 {
            eprintln!("first_ns={ns}");
        } else if i > 8 {
            times.push(ns);
        }
    };
    if feedback {
        let spec = schema(&group);
        let head = start(&spec);
        let mut filter = session.bind_state(&spec, &PORTS).unwrap();
        eprintln!("setup_ns={}", before.elapsed().as_nanos());
        for i in 0..73 {
            let input = chunk(CHUNK, i);
            let now = Instant::now();
            let ticket = head.reserve(&head.version().unwrap()).unwrap();
            let result = filter.run(ticket, &[("chunk", &input)]).unwrap();
            record(i, now.elapsed().as_nanos());
            assert_eq!(result.outputs[0].to_vec_f32(), reference.apply(&input));
            reference.check_state(result.state.get());
        }
        // Separate transfer probe. The executor's result may be shared or
        // borrowed. Only a changed address counts as a new publication buffer.
        let input = chunk(CHUNK, 73);
        let mut addresses = [std::ptr::null(); 2];
        let ticket = head.reserve(&head.version().unwrap()).unwrap();
        #[allow(
            clippy::result_large_err,
            reason = "callback must return nxrt_session::Result"
        )]
        let step = filter
            .run_with_decision(ticket, &[("chunk", &input)], |outputs| {
                assert_eq!(outputs.len(), 3);
                for (ptr, value) in addresses.iter_mut().zip(&outputs[1..]) {
                    *ptr = value.try_as_host_bytes()?.as_ptr();
                }
                Ok(StateDecision::Publish)
            })
            .unwrap()
            .unwrap();
        assert_eq!(step.outputs[0].to_vec_f32(), reference.apply(&input));
        reference.check_state(step.state.get());
        let mut moved = 0;
        for (ptr, port) in addresses.into_iter().zip(PORTS) {
            let bytes = step
                .state
                .get()
                .get(port.slot)
                .unwrap()
                .try_as_host_bytes()
                .unwrap();
            if bytes.as_ptr() != ptr {
                moved += bytes.len();
            }
        }
        eprintln!("publication_relocated_bytes={moved}");
    } else {
        let mut filter = session;
        let mut history = empty();
        eprintln!("setup_ns={}", before.elapsed().as_nanos());
        for i in 0..74 {
            let input = chunk(CHUNK, i);
            let now = Instant::now();
            let [signal, a, b]: [Tensor; 3] = filter
                .run(&[
                    ("chunk", &input),
                    ("raw_in", &history[0]),
                    ("filtered_in", &history[1]),
                ])
                .unwrap()
                .try_into()
                .unwrap();
            history = [a, b];
            if i < 73 {
                record(i, now.elapsed().as_nanos());
            }
            assert_eq!(signal.to_vec_f32(), reference.apply(&input));
            reference.check(history.each_ref());
        }
    }
    times.sort_unstable();
    assert_eq!(times.len(), 64);
    eprintln!(
        "metal={metal} feedback={feedback} warm_p50_ns={} warm_p95_ns={}",
        times[31], times[60]
    );
}

#[test]
#[ignore = "release measurement"]
fn cpu_tensors() {
    measure(false, false);
}
#[test]
#[ignore = "release measurement"]
fn cpu_feedback() {
    measure(false, true);
}
#[test]
#[ignore = "release measurement with the trusted Drift Metal plugin"]
fn metal_tensors() {
    measure(true, false);
}
#[test]
#[ignore = "release measurement with the trusted Drift Metal plugin"]
fn metal_feedback() {
    measure(true, true);
}

mod chain;
