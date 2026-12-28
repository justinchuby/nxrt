use super::*;
use crate::HostTensorAllocator;
use crate::state::{HostPrefixCopy, PrefixResize, ResizeCost};
use nxrt_ir::Attribute;

// Stereo samples and energy are one transaction. The two channels share
// the same position but occupy disjoint contiguous rows in each profile.
fn recorder(
    group: &SharedWeightGroup,
    schema: &TensorStateSpec,
    capacity: usize,
) -> FeedbackSession {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [samples, power, updated, energy] = ["history", "power", "recorded", "energy"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2, capacity])));
    let [frame, square] = ["frame", "square"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2, 1])));
    let [cursor, one, next] = ["cursor", "one", "next"]
        .map(|name| graph.create_named_value(name, DataType::Int64, static_shape([2, 1])));
    graph.set_initializer(
        one,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![2, 1],
            [1i64, 1].into_iter().flat_map(i64::to_le_bytes).collect(),
        ))),
    );
    for id in [cursor, power, frame, samples] {
        graph.add_input(id);
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(frame), Some(frame)],
        vec![square],
    ));
    for (input, value, result) in [(samples, frame, updated), (power, square, energy)] {
        let mut n = Node::new(
            NodeId(0),
            "ScatterElements",
            vec![Some(input), Some(cursor), Some(value)],
            vec![result],
        );
        n.attributes.insert("axis".into(), Attribute::Int(1));
        graph.insert_node(n);
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(cursor), Some(one)],
        vec![next],
    ));
    for id in [energy, next, updated] {
        graph.add_output(id);
    }
    builder(group)
        .weight_sharing_profile_name(format!("frames-{capacity}"))
        .model_graph(graph, Arc::new(WeightStore::new()))
        .build()
        .unwrap()
        .bind_state(
            schema,
            &[
                GraphStateBinding {
                    slot: "position",
                    input: "cursor",
                    output: "next",
                },
                GraphStateBinding {
                    slot: "audio",
                    input: "history",
                    output: "recorded",
                },
                GraphStateBinding {
                    slot: "squares",
                    input: "power",
                    output: "energy",
                },
            ],
        )
        .unwrap()
}

fn schema(group: &SharedWeightGroup) -> TensorStateSpec {
    use StateExtent::{AtMost, Fixed};
    TensorStateSpec::new(
        group,
        vec![
            TensorSlot {
                name: "audio".into(),
                dtype: DataType::Float32,
                shape: vec![Fixed(2), AtMost(5)],
            },
            TensorSlot {
                name: "position".into(),
                dtype: DataType::Int64,
                shape: vec![Fixed(2), Fixed(1)],
            },
            TensorSlot {
                name: "squares".into(),
                dtype: DataType::Float32,
                shape: vec![Fixed(2), AtMost(5)],
            },
        ],
    )
    .unwrap()
}

fn buffer(n: usize, fill: f32) -> Tensor {
    Tensor::from_f32(&[2, n], &vec![fill; 2 * n]).unwrap()
}

fn start(s: &TensorStateSpec, n: usize, fill: f32) -> StateHandle<TensorState> {
    s.start(vec![
        ("position", Tensor::from_i64(&[2, 1], &[0, 0]).unwrap()),
        ("audio", buffer(n, fill)),
        ("squares", buffer(n, -fill)),
    ])
    .unwrap()
}

fn frame(n: i32) -> Tensor {
    Tensor::from_f32(&[2, 1], &[n as f32, -2. * n as f32]).unwrap()
}

fn equal(a: &TensorState, b: &TensorState) {
    for name in ["audio", "squares", "position"] {
        let (a, b) = (a.get(name).unwrap(), b.get(name).unwrap());
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.as_bytes(), b.as_bytes(), "{name}");
    }
}

#[test]
fn grow_stereo_recording_with_the_first_step_or_keep_the_original_bundle() {
    let group = SharedWeightGroup::new("stereo");
    let spec = schema(&group);
    let mut small = recorder(&group, &spec, 3);
    let mut large = recorder(&group, &spec, 5);
    let head = start(&spec, 3, 91.);
    let reference = start(&spec, 5, 7.);
    for n in 1..=2 {
        let f = frame(n);
        small.run(reserve(&head), &[("frame", &f)]).unwrap();
        large.run(reserve(&reference), &[("frame", &f)]).unwrap();
    }
    let old = head.pin().unwrap();
    let fork = old.fork();
    drop(small);
    let seeds = [buffer(5, 7.), buffer(5, -7.)];
    let changes = [
        PrefixResize {
            slot: "squares",
            axis: 1,
            live: 2,
            initializer: &seeds[1],
        },
        PrefixResize {
            slot: "audio",
            axis: 1,
            live: 2,
            initializer: &seeds[0],
        },
    ];
    let f = frame(3);
    let inputs = [("frame", &f)];
    // Reject before copying. A failed destination invocation also has no
    // authority to publish a partially resized bundle.
    let ticket = reserve(&head);
    let base = ticket.base().get();
    let plan = large.plan_resize(base, &changes).unwrap();
    assert_eq!(
        plan.cost(),
        ResizeCost {
            readback_bytes: 0,
            readback_overhead_bytes: 0,
            copied_bytes: 32,
            initialized_bytes: 48,
            borrowed_bytes: 16
        }
    );
    let error = plan.stage(&inputs, 79).err().unwrap();
    assert!(
        error.to_string().contains("80 destination bytes"),
        "{error}"
    );
    assert!(
        large
            .plan_resize(base, &changes)
            .unwrap()
            .stage(&[], 80)
            .is_err()
    );
    assert_eq!(head.version().unwrap(), *old.version());
    let cancel = ticket.cancellation();
    let staged = large
        .plan_resize(base, &changes)
        .unwrap()
        .stage(&inputs, 80)
        .unwrap();
    cancel.cancel();
    let next = reserve(&head);
    assert_eq!(ticket.publish(staged.state), Err(StateConflict::Cancelled));
    assert_eq!(head.version().unwrap(), *old.version());
    let staged = {
        let borrowed = frame(3);
        large
            .plan_resize(next.base().get(), &changes)
            .unwrap()
            .stage(
                StateInputs::ScopedHost(&[("frame", borrowed.borrow_host().unwrap())]),
                80,
            )
            .unwrap()
    };
    let committed = next.publish_pinned(staged.state).unwrap();
    assert_eq!(committed.version().epoch(), old.version().epoch() + 1);
    let expected = large.run(reserve(&reference), &inputs).unwrap();
    equal(committed.get(), expected.state.get());
    assert_eq!(
        committed.get().get("audio").unwrap().to_vec_f32(),
        [1., 2., 3., 7., 7., -2., -4., -6., 7., 7.]
    );
    for n in 4..=5 {
        let f = frame(n);
        let inputs = [("frame", &f)];
        let actual = large.run(reserve(&head), &inputs).unwrap();
        let expected = large.run(reserve(&reference), &inputs).unwrap();
        equal(actual.state.get(), expected.state.get());
    }
    assert_eq!(
        old.get().get("audio").unwrap().to_vec_f32(),
        [1., 2., 91., -2., -4., 91.]
    );
    equal(old.get(), fork.pin().unwrap().get());
    reserve(&head).restore(&old).unwrap();
    equal(head.pin().unwrap().get(), old.get());
}

#[test]
fn reject_missing_duplicate_foreign_and_incompatible_declarations() {
    let group = SharedWeightGroup::new("stereo");
    let spec = schema(&group);
    let mut session = recorder(&group, &spec, 5);
    let pin = start(&spec, 3, 0.).pin().unwrap();
    let seed = buffer(5, 0.);
    let a = PrefixResize {
        slot: "audio",
        axis: 1,
        live: 3,
        initializer: &seed,
    };
    let b = PrefixResize {
        slot: "squares",
        ..a
    };
    assert!(session.plan_resize(pin.get(), &[]).is_err());
    assert!(session.plan_resize(pin.get(), &[a]).is_err());
    for item in [
        a,
        PrefixResize {
            slot: "unknown",
            ..b
        },
        PrefixResize { live: 4, ..b },
        PrefixResize { axis: 0, ..b },
        PrefixResize {
            initializer: &buffer(4, 0.),
            ..b
        },
    ] {
        assert!(session.plan_resize(pin.get(), &[a, item]).is_err());
    }
    let other = start(&schema(&group), 3, 0.).pin().unwrap();
    assert!(session.plan_resize(other.get(), &[a, b]).is_err());
    assert!(session.plan_resize(pin.get(), &[a, b]).is_ok());
}

#[test]
fn physical_copy_matches_each_slice_including_empty_prefixes() {
    use crate::state::feedback::growth::{PrefixFill, PrefixSource};
    let host = HostTensorAllocator::standalone();
    for axis in 0..3 {
        for capacity in 0usize..=4 {
            for resize_to in [capacity + 3, capacity.saturating_sub(2)] {
                if resize_to == capacity {
                    continue;
                }
                let mut old = [2, 3, 4];
                old[axis] = capacity;
                let mut new = old;
                new[axis] = resize_to;
                let src: Vec<_> = (0..old.iter().product::<usize>())
                    .map(|n| n as f32)
                    .collect();
                let source = Tensor::from_f32(&old, &src).unwrap();
                let init: Vec<_> = (0..new.iter().product::<usize>())
                    .map(|n| -1. - n as f32)
                    .collect();
                let seed = Tensor::from_f32(&new, &init).unwrap();
                for live in 0..=capacity.min(resize_to) {
                    let copy = HostPrefixCopy::plan("slice", &source, &seed, axis, live).unwrap();
                    let mut expected = init.clone();
                    for i in 0..new[0] {
                        for j in 0..new[1] {
                            for k in 0..new[2] {
                                if [i, j, k][axis] < live {
                                    expected[(i * new[1] + j) * new[2] + k] =
                                        src[(i * old[1] + j) * old[2] + k];
                                }
                            }
                        }
                    }
                    let result = copy.materialize(&host).unwrap();
                    assert_eq!(result.to_vec_f32(), expected);

                    // A Device readback starts densely packed in the destination.
                    // Exercise overlap within a span and across later source rows.
                    let bytes = source.try_as_host_bytes().unwrap();
                    let fill = PrefixFill::plan(
                        "slice",
                        source.dtype,
                        &old,
                        bytes.len(),
                        &seed,
                        axis,
                        live,
                    )
                    .unwrap();
                    let mut staged = vec![0x55; fill.workspace_bytes()];
                    let read = fill.readback_bytes();
                    let suffix = (capacity - live) * old[axis + 1..].iter().product::<usize>() * 4;
                    assert_eq!(read, if live == 0 { 0 } else { bytes.len() - suffix });
                    staged[..read].copy_from_slice(&bytes[..read]);
                    if read != 0 {
                        assert!(
                            fill.write(
                                PrefixSource::Staged(read - 1),
                                seed.try_as_host_bytes().unwrap(),
                                &mut staged,
                            )
                            .is_err()
                        );
                    }
                    fill.write(
                        PrefixSource::Staged(read),
                        seed.try_as_host_bytes().unwrap(),
                        &mut staged,
                    )
                    .unwrap();
                    assert_eq!(
                        &staged[..fill.destination_bytes()],
                        result.try_as_host_bytes().unwrap()
                    );
                }
            }
        }
    }
}

#[test]
fn reject_changed_storage_type_geometry_and_short_backing() {
    let source = buffer(2, 1.);
    let seed = buffer(4, 0.);
    assert!(HostPrefixCopy::plan("audio", &source, &seed, 2, 1).is_err());
    assert!(HostPrefixCopy::plan("audio", &seed, &source, 1, 3).is_err());
    assert!(HostPrefixCopy::plan("audio", &source, &source, 1, 1).is_err());
    let mut wrong = buffer(4, 0.);
    wrong.dtype = DataType::Int32;
    assert!(HostPrefixCopy::plan("audio", &source, &wrong, 1, 1).is_err());
    let mut short = buffer(1, 0.);
    short.shape = seed.shape.clone();
    assert!(HostPrefixCopy::plan("audio", &source, &short, 1, 2).is_err());
    let mut bad = buffer(2, 1.);
    bad.shape = vec![1, 2];
    assert!(HostPrefixCopy::plan("audio", &bad, &seed, 1, 1).is_err());
    bad.shape = vec![2, usize::MAX];
    assert!(HostPrefixCopy::plan("audio", &source, &bad, 1, 1).is_err());
}
