//! A timestamped sensor updates two slots. Frame policy stays with the caller.
use super::*;
use crate::HostTensorRef;
use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use nxrt_memory_api::DeviceKey;
use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

fn graph() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let n = g.intern_symbol("pixels");
    let frame = g.create_named_value("frame", DataType::Float32, vec![n.into()]);
    let [index, stamp, previous] = ["index", "stamp", "previous"]
        .map(|name| g.create_named_value(name, DataType::Int64, vec![]));
    let [total, sample, next] = ["total", "sample", "next"]
        .map(|name| g.create_named_value(name, DataType::Float32, vec![]));
    let fresh = g.create_named_value("fresh", DataType::Bool, vec![]);
    g.set_inputs(vec![frame, stamp, index, total, previous]);
    for (op, a, b, y) in [
        ("Gather", frame, index, sample),
        ("Add", total, sample, next),
        ("Greater", stamp, previous, fresh),
    ] {
        g.insert_node(Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![y]));
    }
    // The external timestamp itself becomes a feedback output. It must
    // acquire independent storage before the input loan ends.
    g.set_outputs(vec![fresh, stamp, next, sample]);
    g
}

fn stream(spec: &TensorStateSpec) -> StateHandle<TensorState> {
    spec.start(vec![
        ("last", Tensor::from_i64(&[], &[0]).unwrap()),
        ("sum", Tensor::from_f32(&[], &[0.]).unwrap()),
    ])
    .unwrap()
}

const PIXELS: usize = 256 * 1024;

fn feeds<'a>(
    frame: &'a [u8],
    stamp: &'a [u8],
    index: &'a [u8],
) -> [(&'static str, HostTensorRef<'a>); 3] {
    [
        (
            "frame",
            HostTensorRef::new(DataType::Float32, &[PIXELS], frame).unwrap(),
        ),
        (
            "stamp",
            HostTensorRef::new(DataType::Int64, &[], stamp).unwrap(),
        ),
        (
            "index",
            HostTensorRef::new(DataType::Int64, &[], index).unwrap(),
        ),
    ]
}

fn check_stream(state: &StateHandle<TensorState>, stamp: i64, sum: f32) {
    let pin = state.pin().unwrap();
    assert_eq!(pin.get().get("last").unwrap().to_vec_i64(), [stamp]);
    assert_eq!(pin.get().get("sum").unwrap().to_vec_f32(), [sum]);
}

#[test]
fn reuse_a_frame_before_publication_and_discard_late_or_cancelled_updates() {
    let group = SharedWeightGroup::new("streams");
    let spec = TensorStateSpec::new(
        &group,
        [("last", DataType::Int64), ("sum", DataType::Float32)]
            .map(|(name, dtype)| TensorSlot {
                name: name.into(),
                dtype,
                shape: vec![],
            })
            .into(),
    )
    .unwrap();
    let left = stream(&spec);
    let right = stream(&spec);

    // CPU payload funding is smaller than a single frame. The caller owns
    // the frame. Any full input staging would exceed the actual grant.
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64 * 1024,
        0,
    )));
    let resources = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, books).unwrap())
        .unwrap();
    let cpu = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let mut session = SessionBuilder::new()
        .weight_sharing_group(&group)
        .execution_provider(Arc::new(cpu))
        .model_graph(graph(), Default::default())
        .build()
        .unwrap()
        .bind_state(
            &spec,
            &[
                GraphStateBinding {
                    slot: "last",
                    input: "previous",
                    output: "stamp",
                },
                GraphStateBinding {
                    slot: "sum",
                    input: "total",
                    output: "next",
                },
            ],
        )
        .unwrap();
    let mut bytes = vec![0u8; PIXELS * 4 + 8];
    let offset = bytes.as_ptr().align_offset(4);
    let frame = &mut bytes[offset..];
    let index = (PIXELS as i64 - 1).to_le_bytes();
    let mut stamp = 10i64.to_le_bytes();
    let tail = (PIXELS - 1) * 4;
    frame[tail..tail + 4].copy_from_slice(&3f32.to_le_bytes());
    let base = left.version().unwrap();
    let err = session
        .run(
            reserve(&left),
            StateInputs::ScopedHost(&feeds(&frame[1..], &stamp, &index)),
        )
        .err()
        .unwrap();
    let payload = PIXELS * size_of::<f32>();
    assert!(err.to_string().contains(&payload.to_string()), "{err}");
    assert_eq!(left.version().unwrap(), base);

    // A runtime error after binding must also release the frame and ticket.
    let invalid = (PIXELS as i64).to_le_bytes();
    assert!(
        session
            .run(
                reserve(&left),
                StateInputs::ScopedHost(&feeds(frame, &stamp, &invalid))
            )
            .is_err()
    );
    assert_eq!(left.version().unwrap(), base);

    let mut override_slot = feeds(frame, &stamp, &index);
    override_slot[1].0 = "previous";
    let conflict = session
        .run(reserve(&left), StateInputs::ScopedHost(&override_slot))
        .err()
        .unwrap();
    assert!(
        conflict.to_string().contains("bound to a state slot"),
        "{conflict}"
    );
    assert_eq!(left.version().unwrap(), base);

    let ticket = reserve(&left);
    let staged = session
        .stage(
            ticket.base().get(),
            StateInputs::ScopedHost(&feeds(frame, &stamp, &index)),
        )
        .unwrap();
    frame[tail..tail + 4].copy_from_slice(&7f32.to_le_bytes());
    stamp = 4i64.to_le_bytes();
    session
        .run(
            reserve(&right),
            StateInputs::ScopedHost(&feeds(frame, &stamp, &index)),
        )
        .unwrap();
    check_stream(&left, 0, 0.);
    ticket.publish(staged.state).unwrap();
    assert_eq!(staged.outputs[1].to_vec_f32(), [3.]);
    check_stream(&left, 10, 3.);
    check_stream(&right, 4, 7.);

    let cut = left.version().unwrap();
    let delayed = session
        .run_with_decision(
            reserve(&left),
            StateInputs::ScopedHost(&feeds(frame, &stamp, &index)),
            |out| {
                Ok(if out[0].as_bytes() == [1] {
                    StateDecision::Publish
                } else {
                    StateDecision::Abort
                })
            },
        )
        .unwrap();
    assert!(delayed.is_none());

    let ticket = reserve(&left);
    let cancel = ticket.cancellation();
    stamp = 11i64.to_le_bytes();
    let late = session.run_with_decision(
        ticket,
        StateInputs::ScopedHost(&feeds(frame, &stamp, &index)),
        |out| {
            assert_eq!(out[0].as_bytes(), [1]);
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
            Ok(StateDecision::Publish)
        },
    );
    assert!(matches!(
        late,
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!(left.version().unwrap(), cut);
    check_stream(&left, 10, 3.);
    session
        .run(
            reserve(&left),
            StateInputs::ScopedHost(&feeds(frame, &stamp, &index)),
        )
        .unwrap();
    frame.fill(0);
    check_stream(&left, 11, 10.);
    check_stream(&right, 4, 7.);
}
