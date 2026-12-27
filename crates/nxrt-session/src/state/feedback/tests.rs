use super::*;

use crate::{
    DevicePreference, SessionBuilder, SessionError,
    state::{StateConflict, WriteOutcome},
};
use nxrt_ir::{Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use nxrt_loader::WeightStore;

mod growth;
mod sensors;

fn builder(group: &SharedWeightGroup) -> SessionBuilder {
    SessionBuilder::new()
        .device(DevicePreference::Cpu)
        .weight_sharing_group(group)
}

// These two fixed-size feedback graphs use no EP workspace. Enforce
// that bound on every call, including after recovery. Tensor outputs,
// weights and ordinary Rust allocations are outside this pool.
fn without_workspace(group: &SharedWeightGroup) -> SessionBuilder {
    use nxrt_ep_cpu::{CpuExecutionProvider, CpuMemoryResources, DerivedWeightMemory};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
    };

    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        0,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = CpuMemoryResources::new(
        DerivedWeightMemory::governed(books.as_ref(), HolderId::new(1)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool)
    .unwrap();
    let cpu = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    SessionBuilder::new()
        .weight_sharing_group(group)
        .execution_provider(Arc::new(cpu))
}

#[test]
fn feedback_workspace_bound_refuses_a_kernel_that_requires_staging() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, y] = ["x", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float16, static_shape([2, 3, 4])));
    graph.add_input(x);
    graph.insert_node(Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]));
    graph.add_output(y);
    let group = SharedWeightGroup::new("staging-control");
    let mut session = without_workspace(&group)
        .model_graph(graph, Arc::new(WeightStore::new()))
        .build()
        .unwrap();
    let input = Tensor::from_raw(DataType::Float16, vec![2, 3, 4], &[0; 48]).unwrap();
    let error = session.run(&[("x", &input)]).unwrap_err();
    assert!(
        error.to_string().contains("cannot reserve 96 bytes"),
        "{error}"
    );
}

fn solver(group: &SharedWeightGroup, label: &str) -> InferenceSession {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, h, delta, w, h1, d, x1, y] =
        ["x", "h", "delta", "w", "h1", "d", "x1", "y"].map(|name| {
            g.create_named_value(
                format!("{label}{name}"),
                DataType::Float32,
                static_shape([2]),
            )
        });
    for id in [x, h, delta] {
        g.add_input(id);
    }
    g.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [2f32, -1.].into_iter().flat_map(f32::to_le_bytes).collect(),
        ))),
    );
    for (op, a, b, out) in [
        ("Add", h, delta, h1),
        ("Mul", h1, w, d),
        ("Add", x, d, x1),
        ("Add", x1, h1, y),
    ] {
        g.insert_node(Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![out]));
    }
    for out in [h1, y, x1] {
        g.add_output(out);
    }
    without_workspace(group)
        .weight_sharing_profile_name(label)
        .model_graph(g, Arc::new(WeightStore::new()))
        .build()
        .unwrap()
}
fn spec(group: &SharedWeightGroup) -> TensorStateSpec {
    TensorStateSpec::new(
        group,
        ["latent", "momentum"]
            .map(|s| TensorSlot {
                name: s.into(),
                dtype: DataType::Float32,
                shape: vec![StateExtent::AtMost(3)],
            })
            .into(),
    )
    .unwrap()
}
fn ports() -> [GraphStateBinding<'static>; 2] {
    [
        GraphStateBinding {
            slot: "latent",
            input: "ax",
            output: "ax1",
        },
        GraphStateBinding {
            slot: "momentum",
            input: "ah",
            output: "ah1",
        },
    ]
}
fn vector(a: f32, b: f32) -> Tensor {
    Tensor::from_f32(&[2], &[a, b]).unwrap()
}
fn initial(spec: &TensorStateSpec) -> StateHandle<TensorState> {
    spec.start(vec![
        ("momentum", vector(0., 0.)),
        ("latent", vector(1., 2.)),
    ])
    .unwrap()
}
fn reserve(handle: &StateHandle<TensorState>) -> WriteTicket<TensorState> {
    handle.reserve(&handle.version().unwrap()).unwrap()
}
fn check(pin: &VersionPin<TensorState>, x: [f32; 2], h: [f32; 2]) {
    assert_eq!(pin.get().get("latent").unwrap().to_vec_f32(), x);
    assert_eq!(pin.get().get("momentum").unwrap().to_vec_f32(), h);
}

#[test]
fn sibling_profiles_share_weights_and_resume_a_branched_latent_solver() {
    fn thread_safe<T: Send + Sync>() {}
    thread_safe::<StateHandle<TensorState>>();
    let group = SharedWeightGroup::new("solver");
    let schema = spec(&group);
    let head = initial(&schema);
    let mut first = solver(&group, "a").bind_state(&schema, &ports()).unwrap();
    let mut second = solver(&group, "b")
        .bind_state(
            &schema.clone(),
            &[
                GraphStateBinding {
                    slot: "momentum",
                    input: "bh",
                    output: "bh1",
                },
                GraphStateBinding {
                    slot: "latent",
                    input: "bx",
                    output: "bx1",
                },
            ],
        )
        .unwrap();
    assert_eq!(group.stats().deduplicated_bytes_saved, 8);
    let original = head.pin().unwrap();
    let mut staged = None;
    let step = first
        .run_with_decision(reserve(&head), &[("adelta", &vector(1., 2.))], |outputs| {
            check(&head.pin().unwrap(), [1., 2.], [0., 0.]);
            assert!(matches!(
                head.reserve(original.version()),
                Err(StateConflict::Busy)
            ));
            staged = Some(outputs[2].try_as_host_bytes()?.as_ptr());
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    assert_eq!(step.outputs.len(), 1);
    assert_eq!(step.outputs[0].to_vec_f32(), [4., 2.]);
    assert_eq!(
        staged,
        Some(
            step.state
                .get()
                .get("latent")
                .unwrap()
                .try_as_host_bytes()
                .unwrap()
                .as_ptr()
        )
    );
    drop(first);
    assert_eq!(group.stats().active_sessions, 1);
    assert!(matches!(
        head.reserve(original.version()),
        Err(StateConflict::Stale { .. })
    ));
    let fork = step.state.fork();
    let next = second
        .run(reserve(&head), &[("bdelta", &vector(2., 1.))])
        .unwrap();
    check(&next.state, [9., -3.], [3., 3.]);
    let other = second
        .run(reserve(&fork), &[("bdelta", &vector(-1., -2.))])
        .unwrap();
    check(&other.state, [3., 0.], [0., 0.]);
    check(&step.state, [3., 0.], [1., 2.]);
    assert_eq!(reserve(&head).restore(&original).unwrap().epoch(), 3);
    check(&head.pin().unwrap(), [1., 2.], [0., 0.]);
    drop(second);
    assert_eq!(group.stats().active_sessions, 0);
    assert_eq!(group.stats().unique_weights, 0);
    check(&next.state, [9., -3.], [3., 3.]);
    // Resume the checkpoint on a fresh executor and reproduce the
    // uninterrupted trajectory, without changing the other branch.
    reserve(&head).restore(&step.state).unwrap();
    let mut reopened = solver(&group, "a").bind_state(&schema, &ports()).unwrap();
    let replay = reopened
        .run(reserve(&head), &[("adelta", &vector(2., 1.))])
        .unwrap();
    check(&replay.state, [9., -3.], [3., 3.]);
    assert_eq!(replay.outputs[0].as_bytes(), next.outputs[0].as_bytes());
    check(&fork.pin().unwrap(), [3., 0.], [0., 0.]);
}

#[test]
fn failed_steps_release_the_writer_and_never_publish_partial_feedback() {
    let group = SharedWeightGroup::new("solver");
    let spec = spec(&group);
    let head = initial(&spec);
    let mut session = solver(&group, "a").bind_state(&spec, &ports()).unwrap();
    let t = vector(1., 2.);
    let inputs = [("adelta", &t)];
    assert!(session.run(reserve(&head), &[]).is_err());
    assert!(
        session
            .run(reserve(&head), &[("ax", &t), inputs[0]])
            .is_err()
    );
    assert!(
        session
            .run_with_decision(reserve(&head), &inputs, |_| Ok(StateDecision::Abort))
            .unwrap()
            .is_none()
    );
    assert!(
        session
            .run_with_decision(reserve(&head), &inputs, |_| Err(rejected(
                "injected".into()
            )))
            .is_err()
    );
    let early = reserve(&head);
    early.cancellation().cancel();
    assert!(matches!(
        session.run_with_decision(early, &inputs, |_| panic!("cancelled")),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    let late = reserve(&head);
    let cancel = late.cancellation();
    let mut retry = None;
    let result = session.run_with_decision(late, &inputs, |_| {
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        retry = Some(reserve(&head));
        Ok(StateDecision::Publish)
    });
    assert!(matches!(
        result,
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!(head.version().unwrap().epoch(), 0);
    check(&head.pin().unwrap(), [1., 2.], [0., 0.]);
    let step = session.run(retry.unwrap(), &inputs).unwrap();
    check(&step.state, [3., 0.], [1., 2.]);
}

#[test]
fn equal_shapes_and_labels_confer_no_authority() {
    let group = SharedWeightGroup::new("solver");
    let schema = spec(&group);
    assert!(schema.start(vec![("latent", vector(1., 2.))]).is_err());
    assert!(
        schema
            .start(vec![("latent", vector(1., 2.)), ("latent", vector(1., 2.))])
            .is_err()
    );
    assert!(
        solver(&SharedWeightGroup::new("solver"), "a")
            .bind_state(&schema, &ports())
            .is_err()
    );
    let mut overlap = ports();
    overlap[0].output = overlap[1].output;
    assert!(solver(&group, "a").bind_state(&schema, &overlap).is_err());
    let mut s = solver(&group, "a").bind_state(&schema, &ports()).unwrap();
    let foreign = initial(&spec(&group));
    let inputs = [("adelta", &vector(1., 2.))];
    assert!(s.run(reserve(&foreign), &inputs).is_err());
    let wrong = schema
        .start(vec![
            ("latent", Tensor::from_f32(&[1], &[1.]).unwrap()),
            ("momentum", vector(0., 0.)),
        ])
        .unwrap();
    assert!(s.run(reserve(&wrong), &inputs).is_err());
    assert_eq!(wrong.version().unwrap().epoch(), 0);
}

#[test]
fn hidden_generator_cannot_escape_rollback() {
    let group = SharedWeightGroup::new("rng");
    let spec = TensorStateSpec::new(
        &group,
        vec![TensorSlot {
            name: "sample".into(),
            dtype: DataType::Float32,
            shape: vec![StateExtent::Fixed(2)],
        }],
    )
    .unwrap();
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, y] = ["x", "y"].map(|n| g.create_named_value(n, DataType::Float32, static_shape([2])));
    g.add_input(x);
    g.insert_node(Node::new(
        NodeId(0),
        "RandomUniformLike",
        vec![Some(x)],
        vec![y],
    ));
    g.add_output(y);
    let session = builder(&group)
        .model_graph(g, Arc::new(WeightStore::new()))
        .build()
        .unwrap();
    let e = session
        .bind_state(
            &spec,
            &[GraphStateBinding {
                slot: "sample",
                input: "x",
                output: "y",
            }],
        )
        .err()
        .expect("implicit RNG");
    assert!(e.to_string().contains("implicit node state"), "{e}");
}

fn attention_graph() -> (Graph, nxrt_ir::state::KvBinding) {
    use nxrt_ir::{Dim, state::KvBinding};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let past = Dim::Symbolic(g.intern_symbol("past"));
    let next = Dim::Symbolic(g.intern_symbol("next"));
    let mut pair = |names: [&str; 2], length| {
        names.map(|name| {
            let mut shape = static_shape([1, 1, 1, 2]);
            shape[2] = length;
            g.create_named_value(name, DataType::Float32, shape)
        })
    };
    let [pk, pv] = pair(["prior_a", "prior_b"], past);
    let [nk, nv] = pair(["next_a", "next_b"], next);
    let [q, k, v, y] = ["q", "k", "v", "y"]
        .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 1, 1, 2])));
    for id in [q, k, v, pk, pv] {
        g.add_input(id);
    }
    g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![y, nk, nv],
    ));
    for out in [y, nv, nk] {
        g.add_output(out);
    }
    (
        g,
        KvBinding {
            past: [pk, pv],
            present: Some([nk, nv]),
            capacity: 2.try_into().unwrap(),
        },
    )
}

fn attention(group: &SharedWeightGroup) -> StateSession {
    let (g, binding) = attention_graph();
    builder(group)
        .build_kv_graph(g, Arc::new(WeightStore::new()), &[binding])
        .unwrap()
}

#[test]
fn guarded_attention_cannot_retain_an_implicit_generator() {
    let (mut graph, binding) = attention_graph();
    let q = graph.inputs()[0];
    let noise = graph.create_named_value("noise", DataType::Float32, static_shape([1, 1, 1, 2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "RandomUniformLike",
        vec![Some(q)],
        vec![noise],
    ));
    graph.add_output(noise);
    let error = builder(&SharedWeightGroup::new("guarded"))
        .build_kv_graph(graph, Arc::new(WeightStore::new()), &[binding])
        .err()
        .expect("explicit KV cannot roll back an implicit draw");
    assert!(error.to_string().contains("implicit node state"), "{error}");
}

#[test]
fn guarded_attention_checks_lineage_order_and_capacity_across_handoff() {
    use StateExtent::{AtMost, Fixed};
    let group = SharedWeightGroup::new("pair");
    let spec = TensorStateSpec::new(
        &group,
        ["a", "b"]
            .map(|name| TensorSlot {
                name: name.into(),
                dtype: DataType::Float32,
                shape: vec![Fixed(1), Fixed(1), AtMost(3), Fixed(2)],
            })
            .into(),
    )
    .unwrap();
    let ports = [
        GraphStateBinding {
            slot: "a",
            input: "prior_a",
            output: "next_a",
        },
        GraphStateBinding {
            slot: "b",
            input: "prior_b",
            output: "next_b",
        },
    ];
    let mut reversed = ports;
    reversed[0].output = "next_b";
    reversed[1].output = "next_a";
    assert!(attention(&group).bind_state(&spec, &reversed).is_err());
    let a = attention(&group);
    assert!(a.plan().imports_history("prior_a"));
    assert!(a.plan().imports_history("prior_b"));
    assert!(!a.plan().imports_history("k"));
    assert!(!a.plan().imports_history("next_a"));
    assert!(
        a.plan()
            .validate_feedback(&[("prior_a", "next_a")])
            .is_err()
    );
    assert!(a.plan().validate_feedback(&[("prior_a", "y")]).is_err());
    let mut first = a.bind_state(&spec, &ports).unwrap();
    let mut second = attention(&group).bind_state(&spec, &ports).unwrap();
    let empty = || Tensor::from_f32(&[1, 1, 0, 2], &[]).unwrap();
    let head = spec.start(vec![("a", empty()), ("b", empty())]).unwrap();
    let empty_pin = head.pin().unwrap();
    let seed = Tensor::from_f32(&[1, 1, 1, 2], &[0., 0.]).unwrap();
    let error = second
        .plan_growth(
            empty_pin.get(),
            &[crate::state::PrefixGrowth {
                slot: "a",
                axis: 2,
                live: 0,
                initializer: &seed,
            }],
        )
        .err()
        .unwrap();
    assert!(error.to_string().contains("unpadded history"), "{error}");
    let row = |x, y| Tensor::from_f32(&[1, 1, 1, 2], &[x, y]).unwrap();
    let q = row(0., 0.);
    let one = first
        .run(
            reserve(&head),
            &[("q", &q), ("k", &row(1., 2.)), ("v", &row(3., 4.))],
        )
        .unwrap();
    drop(first);
    assert_eq!(one.outputs[0].to_vec_f32(), [3., 4.]);
    let inputs = [("q", &q), ("k", &row(5., 6.)), ("v", &row(7., 8.))];
    let sibling = head.pin().unwrap().fork();
    let reference = second.run(reserve(&sibling), &inputs).unwrap();
    let loans = inputs.map(|(name, t)| (name, t.borrow_host().unwrap()));
    let two = second
        .run(reserve(&head), StateInputs::ScopedHost(&loans))
        .unwrap();
    assert_eq!(two.outputs[0].to_vec_f32(), [5., 6.]);
    assert_eq!(two.outputs[0].as_bytes(), reference.outputs[0].as_bytes());
    for name in ["a", "b"] {
        assert_eq!(
            two.state.get().get(name).unwrap().as_bytes(),
            reference.state.get().get(name).unwrap().as_bytes()
        );
    }
    assert_eq!(
        two.state.get().get("a").unwrap().to_vec_f32(),
        [1., 2., 5., 6.]
    );
    assert_eq!(
        two.state.get().get("b").unwrap().to_vec_f32(),
        [3., 4., 7., 8.]
    );
    assert!(
        second
            .run(reserve(&head), StateInputs::ScopedHost(&loans))
            .is_err()
    );
    assert!(second.run(reserve(&head), &inputs).is_err());
    assert_eq!(head.version().unwrap(), *two.state.version());
    assert_eq!(one.state.get().get("b").unwrap().to_vec_f32(), [3., 4.]);
}

#[test]
fn streaming_ring_wraps_and_flushes_samples_and_cursor_together() {
    let group = SharedWeightGroup::new("stream");
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [samples, next_samples] = ["samples", "updated"]
        .map(|n| g.create_named_value(n, DataType::Float32, static_shape([3])));
    let frame = g.create_named_value("frame", DataType::Float32, static_shape([1]));
    let [cursor, incremented, next_cursor, one, cap] =
        ["cursor", "incremented", "next", "one", "cap"]
            .map(|n| g.create_named_value(n, DataType::Int64, static_shape([1])));
    for id in [samples, frame, cursor] {
        g.add_input(id);
    }
    for (id, n) in [(one, 1i64), (cap, 3)] {
        g.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                n.to_le_bytes().to_vec(),
            ))),
        );
    }
    g.insert_node(Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(samples), Some(cursor), Some(frame)],
        vec![next_samples],
    ));
    for (op, a, b, out) in [
        ("Add", cursor, one, incremented),
        ("Mod", incremented, cap, next_cursor),
    ] {
        g.insert_node(Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![out]));
    }
    g.add_output(next_samples);
    g.add_output(next_cursor);
    let spec = TensorStateSpec::new(
        &group,
        vec![
            TensorSlot {
                name: "samples".into(),
                dtype: DataType::Float32,
                shape: vec![StateExtent::Fixed(3)],
            },
            TensorSlot {
                name: "cursor".into(),
                dtype: DataType::Int64,
                shape: vec![StateExtent::Fixed(1)],
            },
        ],
    )
    .unwrap();
    let open = || {
        without_workspace(&group)
            .model_graph(g.clone(), Arc::new(WeightStore::new()))
            .build()
            .unwrap()
            .bind_state(
                &spec,
                &[
                    GraphStateBinding {
                        slot: "cursor",
                        input: "cursor",
                        output: "next",
                    },
                    GraphStateBinding {
                        slot: "samples",
                        input: "samples",
                        output: "updated",
                    },
                ],
            )
            .unwrap()
    };
    let mut session = open();
    let head = spec
        .start(vec![
            ("samples", Tensor::from_f32(&[3], &[0.; 3]).unwrap()),
            ("cursor", Tensor::from_i64(&[1], &[0]).unwrap()),
        ])
        .unwrap();
    let empty = head.pin().unwrap();
    let mut oracle = [0.; 3];
    for i in 0..32 {
        let value = (i + 1) as f32;
        let frame = Tensor::from_f32(&[1], &[value]).unwrap();
        let inputs = [("frame", &frame)];
        if i == 3 {
            let old = head.pin().unwrap();
            assert!(
                session
                    .run_with_decision(reserve(&head), &inputs, |_| Ok(StateDecision::Abort))
                    .unwrap()
                    .is_none()
            );
            assert_eq!(old.version(), &head.version().unwrap());
            assert_eq!(old.get().get("samples").unwrap().to_vec_f32(), oracle);
        }
        let step = session.run(reserve(&head), &inputs).unwrap();
        assert!(step.outputs.is_empty());
        oracle[i % 3] = value;
        assert_eq!(
            step.state.get().get("samples").unwrap().to_vec_f32(),
            oracle
        );
        assert_eq!(
            step.state.get().get("cursor").unwrap().to_vec_i64(),
            [((i + 1) % 3) as i64]
        );
    }
    // No suspended call or surviving executor. The branch writes a
    // different sample at the wrap position while the parent flushes.
    let flushed = head.pin().unwrap();
    let fork = flushed.fork();
    drop(session);
    assert_eq!(group.stats().active_sessions, 0);
    let mut session = open();
    let alternate = session
        .run(
            reserve(&fork),
            &[("frame", &Tensor::from_f32(&[1], &[-5.]).unwrap())],
        )
        .unwrap();
    let check_ring = |pin: &VersionPin<TensorState>, samples: [f32; 3], cursor: i64| {
        assert_eq!(pin.get().get("samples").unwrap().to_vec_f32(), samples);
        assert_eq!(pin.get().get("cursor").unwrap().to_vec_i64(), [cursor]);
    };
    check_ring(&alternate.state, [31., 32., -5.], 0);
    let flush = reserve(&head);
    assert_eq!(flush.cancellation().cancel(), WriteOutcome::Aborted);
    assert_eq!(flush.restore(&empty), Err(StateConflict::Cancelled));
    assert_eq!(head.version().unwrap(), *flushed.version());
    check_ring(&head.pin().unwrap(), oracle, 2);
    reserve(&head).restore(&empty).unwrap();
    check_ring(&head.pin().unwrap(), [0.; 3], 0);
    let step = session
        .run(
            reserve(&head),
            &[("frame", &Tensor::from_f32(&[1], &[9.]).unwrap())],
        )
        .unwrap();
    check_ring(&step.state, [9., 0., 0.], 1);
    check_ring(&fork.pin().unwrap(), [31., 32., -5.], 0);
    check_ring(&flushed, oracle, 2);
    reserve(&head).restore(&flushed).unwrap();
    let resumed = session
        .run(
            reserve(&head),
            &[("frame", &Tensor::from_f32(&[1], &[33.]).unwrap())],
        )
        .unwrap();
    check_ring(&resumed.state, [31., 32., 33.], 0);
}
