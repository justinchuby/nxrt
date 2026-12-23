//! A stochastic graph loop owns iteration. Only the complete invocation
//! participates in publication. Scan rows expose every executed draw.
use super::*;
use nxrt_session::{
    SessionError, SharedWeightGroup,
    state::{
        FeedbackSession, GraphStateBinding, StateConflict, StateDecision, StateExtent, StateHandle,
        TensorSlot, TensorState, TensorStateSpec, WriteOutcome,
    },
};

fn execute(
    session: &mut FeedbackSession,
    head: &StateHandle<TensorState>,
    trips: i64,
    start: bool,
) -> Vec<u8> {
    let ticket = head.reserve(&head.version().unwrap()).unwrap();
    let step = session
        .run(
            ticket,
            &[("trips", &int(&[], &[trips])), ("start", &boolean(start))],
        )
        .unwrap();
    let [trace] = step.outputs.as_slice() else {
        panic!("expected only the draw trace")
    };
    let count = if start { trips.min(2) as usize } else { 0 };
    assert_eq!(trace.shape, [count, 4]);
    trace.as_bytes().to_vec()
}

fn check(head: &StateHandle<TensorState>, counter: u32, latent: &[f32]) {
    let pin = head.pin().unwrap();
    let state = pin.get();
    assert_eq!(
        state.get("r").unwrap().as_bytes(),
        [counter, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
    );
    assert_eq!(state.get("x").unwrap().to_vec_f32(), latent);
}

#[test]
fn cancelled_loop_replays_executed_draws_and_latent_on_a_fresh_sibling() {
    let bytes = denoising::model(builder()).unwrap();
    let group = SharedWeightGroup::new("loop");
    let spec = TensorStateSpec::new(
        &group,
        [("x", DataType::Float32, 4), ("r", DataType::Uint32, 6)]
            .map(|(name, dtype, width)| TensorSlot {
                name: name.into(),
                dtype,
                shape: vec![StateExtent::Fixed(width)],
            })
            .into(),
    )
    .unwrap();
    let bind = || {
        InferenceSession::builder()
            .device(DevicePreference::Cpu)
            .model_bytes(bytes.clone())
            .weight_sharing_group(&group)
            .build()
            .unwrap()
            .bind_state(
                &spec,
                &[("x", "y"), ("r", "s")].map(|(input, output)| GraphStateBinding {
                    slot: input,
                    input,
                    output,
                }),
            )
            .unwrap()
    };
    let init = [0., 2., 4., 6.];
    let head = spec
        .start(vec![
            ("x", float(&[4], &init)),
            ("r", Tensor::zeros(DataType::Uint32, vec![6]).unwrap()),
        ])
        .unwrap();
    let cold = head.pin().unwrap();
    let reference = cold.fork();
    let mut single = bind();
    let expected = [
        execute(&mut single, &reference, 1, true),
        execute(&mut single, &reference, 1, true),
    ]
    .concat();
    assert_eq!(
        expected,
        [
            0x6627e8d5u32,
            0xe169c58d,
            0xbc57ac4c,
            0x9b00dbd8,
            0xf8e4cca4,
            0x5cb200db,
            0xb1a574eb,
            0x097eff67
        ]
        .map(u32::to_le_bytes)
        .concat()
    );
    check(&reference, 2, &[-0.5, 2., 1.5, 2.]);

    let mut session = bind();
    let ticket = head.reserve(cold.version()).unwrap();
    let cancel = ticket.cancellation();
    #[allow(clippy::result_large_err, reason = "session decision callback")]
    let result = session.run_with_decision(
        ticket,
        &[("trips", &int(&[], &[7])), ("start", &boolean(true))],
        |outputs| {
            assert_eq!(outputs[2].as_bytes(), expected);
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
            Ok(StateDecision::Publish)
        },
    );
    assert!(matches!(
        result,
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    drop(session);
    assert_eq!(head.version().unwrap(), *cold.version());
    check(&head, 0, &init);

    let mut retry = bind();
    assert_eq!(execute(&mut retry, &head, 7, true), expected);
    check(&head, 2, &[-0.5, 2., 1.5, 2.]);
    for (bound, start) in [(0, true), (7, false)] {
        assert!(execute(&mut retry, &head, bound, start).is_empty());
        check(&head, 2, &[-0.5, 2., 1.5, 2.]);
    }
    assert_eq!(
        execute(&mut retry, &head, 1, true),
        execute(&mut single, &reference, 1, true)
    );
    check(
        &head,
        3,
        &reference
            .pin()
            .unwrap()
            .get()
            .get("x")
            .unwrap()
            .to_vec_f32(),
    );
}
