//! Direct ANE bank execution under the shared session publication protocol.
use super::*;
use nxrt_ep_ane::{AneExecutionProvider, AneFeedbackState};
use nxrt_ep_api::state_region::FeedbackCapacity;
use nxrt_ep_api::{DevicePtr, DevicePtrMut, EpConfig, ExecutionProvider, TensorMut, TensorView};
use nxrt_ir::DeviceId;
use nxrt_session::state::{StateConflict, StateHandle, WriteOutcome};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SHAPE: [usize; 4] = [1, 16, 1, 1];
const STRIDES: [i64; 4] = [16, 1, 1, 1];
const LINKS: [(usize, usize); 2] = [(2, 0), (0, 2)];

fn graph(dtype: DataType) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [a, b, x, next_a, next_b, y] = ["a", "b", "x", "next_a", "next_b", "y"]
        .map(|name| g.create_named_value(name, dtype, static_shape(SHAPE)));
    g.set_inputs(vec![b, x, a]);
    g.set_outputs(vec![next_a, y, next_b]);
    for (left, right, out) in [(a, x, next_a), (b, next_a, next_b), (next_b, x, y)] {
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(left), Some(right)],
            vec![out],
        ));
    }
    g
}

#[test]
fn feedback_rejects_invalid_ports_and_size_before_device_access() {
    let ep = AneExecutionProvider::default();
    let mut g = graph(Float16);
    let check = |g: &Graph, links: &[(usize, usize)], count, limit, msg: &str| {
        let e = ep
            .compile_feedback(
                g,
                links,
                FeedbackCapacity {
                    banks: count,
                    lanes: 1,
                    max_buffer_bytes: limit,
                },
            )
            .err()
            .expect("must reject");
        assert!(e.to_string().contains(msg), "{e}");
    };
    for lanes in [0, 2, usize::MAX] {
        let err = ep
            .compile_feedback(
                &g,
                &LINKS,
                FeedbackCapacity {
                    banks: 2,
                    lanes,
                    max_buffer_bytes: 4096,
                },
            )
            .err()
            .unwrap();
        assert!(err.to_string().contains("lanes"), "{err}");
    }
    check(&g, &[], 2, 4096, "at least one");
    check(&g, &LINKS, 1, 4096, "two banks");
    check(&g, &[(2, 0), (2, 2)], 2, 4096, "duplicate feedback input");
    check(&g, &[(2, 0), (0, 0)], 2, 4096, "duplicate feedback output");
    check(&g, &[(3, 0)], 2, 4096, "invalid feedback input");
    check(&g, &[(0, 3)], 2, 4096, "invalid feedback output");
    check(&g, &LINKS, usize::MAX, 4096, "overflow");
    check(&g, &LINKS, 2, 127, "budget");
    let y = g.outputs()[0];
    g.value_mut(y).set_dtype(DataType::Float32);
    check(&g, &LINKS, 2, 4096, "equal fixed");
    g.value_mut(y).set_dtype(Float16);
    g.value_mut(y).set_dim(1, nxrt_ir::Dim::Static(8));
    check(&g, &LINKS, 2, 4096, "equal fixed");
}

fn input<T>(data: &[T; 16], dtype: DataType) -> TensorView<'_> {
    TensorView::new(
        DevicePtr(data.as_ptr().cast()),
        dtype,
        &SHAPE,
        &STRIDES,
        DeviceId::cpu(),
    )
}
fn output<T>(data: &mut [T; 16], dtype: DataType) -> TensorMut<'_> {
    TensorMut::new(
        DevicePtrMut(data.as_mut_ptr().cast()),
        dtype,
        &SHAPE,
        &STRIDES,
        DeviceId::cpu(),
    )
}

fn exercise<T: Copy + std::fmt::Debug + PartialEq>(
    dtype: DataType,
    encode: fn(f32) -> T,
) -> Result<()> {
    let mut ep = AneExecutionProvider::default();
    ep.initialize(&EpConfig {
        options: [("allow_fp16_compute".into(), "1".into())].into(),
    })?;
    let g = graph(dtype);
    let make = |banks, limit| {
        ep.compile_feedback(
            &g,
            &LINKS,
            FeedbackCapacity {
                banks,
                lanes: 1,
                max_buffer_bytes: limit,
            },
        )
    };
    let mut plan = make(3, 1 << 20)?;
    let storage = plan.storage();
    assert_eq!(storage.state_bytes, 32 * std::mem::size_of::<T>());
    assert!(
        storage.bank_bytes >= 3 * storage.state_bytes
            && storage.staging_bytes >= storage.state_bytes
    );
    println!("{dtype:?} {storage:?}");
    let total = storage.bank_bytes + storage.staging_bytes;
    assert!(
        make(3, total - 1)
            .err()
            .unwrap()
            .to_string()
            .contains("budget")
    );
    let mut other = make(3, total)?;
    let vals =
        |factor: f32, offset: f32| std::array::from_fn(|i| encode(i as f32 * factor + offset));
    let a = vals(1., 0.);
    let b = vals(2., 0.);
    assert!(plan.seed(&[input(&a, dtype)]).is_err());
    let mut bad = input(&b, dtype);
    bad.shape = &[1, 8, 1, 1];
    assert!(plan.seed(&[input(&b, dtype), bad]).is_err());
    let state = plan.seed(&[input(&a, dtype), input(&b, dtype)])?;
    let head = StateHandle::new(state);
    let pin = head.pin()?;
    let sibling = pin.fork();
    let check = |state: &AneFeedbackState, expected_a, expected_b| -> Result<()> {
        let mut a = vals(0., -1.);
        let mut b = a;
        state.read(&mut [output(&mut a, dtype), output(&mut b, dtype)])?;
        assert_eq!(a, expected_a);
        assert_eq!(b, expected_b);
        Ok(())
    };
    let x = vals(0., 2.);
    let mut y = vals(0., -1.);
    let before = y;
    assert!(pin.get().read(&mut [output(&mut y, dtype)]).is_err());
    assert!(
        plan.stage(pin.get(), &[], &mut [output(&mut y, dtype)])
            .is_err()
    );
    assert!(plan.stage(pin.get(), &[input(&x, dtype)], &mut []).is_err());
    assert!(
        other
            .stage(pin.get(), &[input(&x, dtype)], &mut [output(&mut y, dtype)])
            .err()
            .unwrap()
            .to_string()
            .contains("foreign")
    );
    assert_eq!(before, y);
    let cancelled = head.reserve(pin.version())?;
    let candidate = plan.stage(pin.get(), &[input(&x, dtype)], &mut [output(&mut y, dtype)])?;
    assert_eq!(y, vals(3., 4.));
    assert_eq!(cancelled.cancellation().cancel(), WriteOutcome::Aborted);
    assert_eq!(cancelled.publish(candidate), Err(StateConflict::Cancelled));
    assert_eq!(head.version()?, *pin.version());
    for (branch, delta) in [(&head, 2.), (&sibling, -4.)] {
        let ticket = branch.reserve(&branch.version()?)?;
        let next = plan.stage(
            ticket.base().get(),
            &[input(&vals(0., delta), dtype)],
            &mut [output(&mut y, dtype)],
        )?;
        assert_eq!(y, vals(3., 2. * delta));
        ticket.publish(next)?;
    }
    let saved = head.pin()?;
    let prior = y;
    assert!(
        plan.stage(
            saved.get(),
            &[input(&x, dtype)],
            &mut [output(&mut y, dtype)]
        )
        .err()
        .unwrap()
        .to_string()
        .contains("pinned")
    );
    assert_eq!(prior, y);
    check(pin.get(), a, b)?;
    check(sibling.pin()?.get(), vals(1., -4.), vals(3., -4.))?;
    drop(pin);
    let ticket = head.reserve(saved.version())?;
    let next = plan.stage(
        saved.get(),
        &[input(&x, dtype)],
        &mut [output(&mut y, dtype)],
    )?;
    ticket.publish(next)?;
    assert_eq!(y, vals(4., 8.));
    drop(plan);
    check(saved.get(), vals(1., 2.), vals(3., 2.))?;
    check(head.pin()?.get(), vals(1., 4.), vals(4., 6.))?;
    // Transfer explicitly after the original program and its request cache drop.
    let mut left = before;
    let mut right = before;
    saved
        .get()
        .read(&mut [output(&mut left, dtype), output(&mut right, dtype)])?;
    let imported = other.seed(&[input(&left, dtype), input(&right, dtype)])?;
    let resumed = other.stage(&imported, &[input(&x, dtype)], &mut [output(&mut y, dtype)])?;
    check(&resumed, vals(1., 4.), vals(4., 6.))?;
    assert_eq!(y, vals(4., 8.));
    Ok(())
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn resident_feedback_keeps_pinned_versions_across_abort_and_reuse() -> Result<()> {
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    exercise(Float16, f16::from_f32)?;
    exercise(DataType::Float32, |v| v)
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurfaces"]
fn async_feedback_isolates_cancelled_and_replacement_writers() -> Result<()> {
    use std::time::Duration;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;

    let mut ep = AneExecutionProvider::default();
    ep.initialize(&EpConfig {
        options: [("allow_fp16_compute".into(), "1".into())].into(),
    })?;
    let dtype = DataType::Float32;
    let g = graph(dtype);
    let build = |lanes, max_buffer_bytes| {
        ep.compile_feedback(
            &g,
            &LINKS,
            FeedbackCapacity {
                banks: 3,
                lanes,
                max_buffer_bytes,
            },
        )
    };
    let seed = [input(&[1f32; 16], dtype), input(&[4f32; 16], dtype)];
    let single = {
        let mut plan = build(1, 1 << 20)?;
        let base = plan.seed(&seed)?;
        let pending = plan.submit(&base, &[input(&[2f32; 16], dtype)])?;
        let free = plan.availability();
        assert!(free.can_seed() && !free.can_submit());
        let other = plan.seed(&seed)?;
        assert!(!plan.availability().can_seed());
        pending.discard()?;
        assert!(plan.availability().can_submit());
        drop(other);
        plan.storage()
    };
    let required = single.bank_bytes + 2 * single.staging_bytes;
    assert!(
        build(2, required - 1)
            .err()
            .unwrap()
            .to_string()
            .contains("budget")
    );
    let mut plan = build(2, required)?;
    let storage = plan.storage();
    assert_eq!(storage.lanes, 2);
    assert_eq!(storage.bank_bytes, single.bank_bytes);
    assert_eq!(storage.staging_bytes, single.staging_bytes * 2);
    println!("async {storage:?}");
    let head = StateHandle::new(plan.seed(&seed)?);
    let first = head.reserve(&head.version()?)?;
    let mut data = [2f32; 16];
    let old = plan.submit(first.base().get(), &[input(&data, dtype)])?;
    assert_eq!(first.cancellation().cancel(), WriteOutcome::Aborted);
    let retry = head.reserve(&head.version()?)?;
    data.fill(3.);
    let fresh = plan.submit(retry.base().get(), &[input(&data, dtype)])?;
    data.fill(-100.);
    // Even completed requests own their ordinary outputs until consumed.
    assert!(fresh.wait_timeout(Duration::from_secs(30)));
    assert!(fresh.is_finished());
    let free = plan.availability();
    assert_eq!((free.free_banks, free.free_lanes), (0, 0));
    let busy = plan
        .submit(retry.base().get(), &[input(&data, dtype)])
        .err()
        .unwrap();
    assert!(busy.to_string().contains("lanes are busy"), "{busy}");
    assert!(
        plan.seed(&seed)
            .err()
            .unwrap()
            .to_string()
            .contains("pinned")
    );
    let mut y = [-1f32; 16];
    assert!(
        plan.stage(
            retry.base().get(),
            &[input(&data, dtype)],
            &mut [output(&mut y, dtype)]
        )
        .is_err()
    );
    assert_eq!(y, [-1.; 16]);
    let accepted = fresh.finish(&mut [output(&mut y, dtype)])?;
    let free = plan.availability();
    assert_eq!((free.free_banks, free.free_lanes), (0, 1));
    assert_eq!(y, [11.; 16]);
    retry.publish(accepted)?;
    let stale = old.finish(&mut [output(&mut y, dtype)])?;
    assert_eq!(y, [9.; 16]);
    assert_eq!(first.publish(stale), Err(StateConflict::Cancelled));
    let committed = head.pin()?;
    assert_eq!(committed.version().epoch(), 1);
    let x = [input(&[1f32; 16], dtype)];
    // Repeatedly recycle both lanes after abandoning or rejecting a result.
    for _ in 0..8 {
        let a = plan.submit(committed.get(), &x)?;
        let b = plan.submit(committed.get(), &x)?;
        drop(a);
        b.discard()?;
    }
    assert!(plan.submit(committed.get(), &x)?.finish(&mut []).is_err());
    let completed = plan.stage(committed.get(), &x, &mut [output(&mut y, dtype)])?;
    assert_eq!(y, [14.; 16]);
    drop(completed);
    let final_job = plan.submit(committed.get(), &x)?;
    drop(committed);
    drop(head);
    drop(plan);
    let state = final_job.finish(&mut [output(&mut y, dtype)])?;
    assert_eq!(y, [14.; 16]);
    let mut a = [0f32; 16];
    let mut b = a;
    state.read(&mut [output(&mut a, dtype), output(&mut b, dtype)])?;
    assert_eq!(a, [5.; 16]);
    assert_eq!(b, [13.; 16]);
    Ok(())
}
