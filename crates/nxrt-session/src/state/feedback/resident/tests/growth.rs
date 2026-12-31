use super::*;
use crate::state::PrefixResize;
use nxrt_memory_api::Tier;
use nxrt_memory_governor::MemoryAuthority;

mod feeds;
mod moves;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod recovery_probe;
mod standby;

const LIMITS: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 32,
    device_inputs: 36,
};

fn profiles() -> (SharedWeightGroup, TensorStateSpec) {
    let group = SharedWeightGroup::new("feedback-growth");
    let spec = schema_for(&group);
    (group, spec)
}

fn schema_for(group: &SharedWeightGroup) -> TensorStateSpec {
    TensorStateSpec::new(group, profile_slots()).unwrap()
}

fn profile_slots() -> Vec<TensorSlot> {
    vec![
        TensorSlot {
            name: "v".into(),
            dtype: DataType::Float32,
            shape: vec![StateExtent::Fixed(1)],
        },
        TensorSlot {
            name: "x".into(),
            dtype: DataType::Float32,
            shape: vec![StateExtent::Fixed(2), StateExtent::AtMost(4)],
        },
    ]
}

struct Fixture {
    plan: ResidentFeedbackSession,
    image: libloading::Library,
}

impl Fixture {
    fn live_allocations(&self) -> usize {
        // SAFETY: the local test image exports this no-argument size_t accessor.
        unsafe {
            self.image
                .get::<unsafe extern "C" fn() -> usize>(b"fixture_growth_live_allocations\0")
                .unwrap()()
        }
    }

    fn bytes(&self) -> usize {
        // SAFETY: this fixture exports exactly the no-argument size_t accessor.
        unsafe {
            self.image
                .get::<unsafe extern "C" fn() -> usize>(b"fixture_growth_bytes\0")
                .unwrap()()
        }
    }

    fn last_source(&self) -> usize {
        // SAFETY: this fixture exports uintptr_t(void). Never dereference the result.
        unsafe {
            self.image
                .get::<unsafe extern "C" fn() -> usize>(b"fixture_growth_from\0")
                .unwrap()()
        }
    }

    fn last_destination(&self) -> usize {
        // SAFETY: this fixture exports uintptr_t(void). Never dereference the result.
        unsafe {
            self.image
                .get::<unsafe extern "C" fn() -> usize>(b"fixture_growth_to\0")
                .unwrap()()
        }
    }

    fn outputs(&self) -> Vec<PluginDeviceAllocation> {
        outputs(&self.plan)
    }
}

fn outputs(plan: &ResidentFeedbackSession) -> Vec<PluginDeviceAllocation> {
    let mut sizes = [0; 2];
    for (pair, dims) in &plan.layout.slots {
        sizes[pair.output] = dims.iter().product::<usize>() * 4;
    }
    sizes
        .into_iter()
        .map(|n| plan.stream().allocate(n).unwrap())
        .collect()
}

fn fixture(
    label: &str,
    name: &str,
    group: &SharedWeightGroup,
    spec: &TensorStateSpec,
    capacity: usize,
) -> (impl Drop, Fixture) {
    fixture_on(label, name, group, spec, capacity, test_cpu())
}

fn test_cpu() -> Arc<nxrt_ep_cpu::CpuExecutionProvider> {
    Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap())
}

fn fixture_on(
    label: &str,
    name: &str,
    group: &SharedWeightGroup,
    spec: &TensorStateSpec,
    capacity: usize,
    cpu: Arc<nxrt_ep_cpu::CpuExecutionProvider>,
) -> (impl Drop, Fixture) {
    let (dir, image, plugin) = growth_plugin(label, name);
    let plan = build_plan(plugin, group, spec, capacity, cpu);
    (dir, Fixture { plan, image })
}

fn growth_plugin(
    label: &str,
    name: &str,
) -> (impl Drop, libloading::Library, StrictDevicePluginSpec) {
    let (dir, path) = crate::plugin_provider::domain_tests::device_fixture(label);
    // SAFETY: the test's local C image implements these static two-Add graphs.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    let plugin = unsafe {
        StrictDevicePluginSpec::new(
            path,
            Some(name.into()),
            "fixture",
            DeviceType::Custom(42),
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap();
    (dir, image, plugin)
}

fn build_plan(
    plugin: StrictDevicePluginSpec,
    group: &SharedWeightGroup,
    spec: &TensorStateSpec,
    capacity: usize,
    cpu: Arc<nxrt_ep_cpu::CpuExecutionProvider>,
) -> ResidentFeedbackSession {
    let provider = Arc::new(PluginExecutionProvider::new(plugin, cpu).unwrap());
    let session = InferenceSession::builder()
        .model_graph(profile_graph(capacity), Default::default())
        .execution_provider(provider.clone())
        .weight_sharing_group(group)
        .build()
        .unwrap();
    bind_pair(&provider, &session, spec, false)
}

fn profile_graph(capacity: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, x1] = ["x", "x1"]
        .map(|n| g.create_named_value(n, DataType::Float32, static_shape([2, capacity])));
    let [v, v1] =
        ["v", "v1"].map(|n| g.create_named_value(n, DataType::Float32, static_shape([1])));
    g.set_inputs(vec![x, v]);
    g.set_outputs(if capacity == 2 {
        vec![x1, v1]
    } else {
        vec![v1, x1]
    });
    for (a, out) in [(x, x1), (v, v1)] {
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(v)],
            vec![out],
        ));
    }
    g
}

fn host_profile(
    group: &SharedWeightGroup,
    spec: &TensorStateSpec,
    capacity: usize,
) -> crate::state::FeedbackSession {
    bind_host(group, spec, profile_graph(capacity))
}

fn bind_host(
    group: &SharedWeightGroup,
    spec: &TensorStateSpec,
    graph: Graph,
) -> crate::state::FeedbackSession {
    bind_host_on(group, spec, graph, test_cpu())
}

fn bind_host_on(
    group: &SharedWeightGroup,
    spec: &TensorStateSpec,
    graph: Graph,
    cpu: Arc<nxrt_ep_cpu::CpuExecutionProvider>,
) -> crate::state::FeedbackSession {
    InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(cpu)
        .weight_sharing_group(group)
        .build()
        .unwrap()
        .bind_state(
            spec,
            &[
                GraphStateBinding {
                    slot: "x",
                    input: "x",
                    output: "x1",
                },
                GraphStateBinding {
                    slot: "v",
                    input: "v",
                    output: "v1",
                },
            ],
        )
        .unwrap()
}

fn initial_bundle(spec: &TensorStateSpec) -> TensorState {
    spec.initial(vec![
        (
            "x",
            Tensor::from_f32(&[2, 2], &[1., 91., -1., 92.]).unwrap(),
        ),
        ("v", Tensor::from_f32(&[1], &[2.]).unwrap()),
    ])
    .unwrap()
}

fn start(a: &ResidentFeedbackSession, spec: &TensorStateSpec) -> ResidentHandle {
    a.start(initial_bundle(spec)).unwrap()
}

fn check_values(pin: &ResidentPin, x: &[f32], v: f32) {
    let host = pin
        .get()
        .download(&HostTensorAllocator::standalone())
        .unwrap();
    assert_eq!(host.get("x").unwrap().to_vec_f32(), x);
    assert_eq!(host.get("v").unwrap().to_vec_f32(), [v]);
}

fn initializer() -> Tensor {
    Tensor::from_f32(&[2, 4], &[0., 11., 12., 13., 0., 21., 22., 23.]).unwrap()
}

fn change(seed: &Tensor) -> PrefixResize<'_> {
    PrefixResize {
        slot: "x",
        axis: 1,
        live: 1,
        initializer: seed,
    }
}

#[test]
fn return_to_pinned_device_reuses_both_slots_without_reviving_a_stale_transfer() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("return-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("return-b", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let old = head.pin().unwrap();
    let outward = b
        .plan
        .plan_handoff(&old)
        .unwrap()
        .stage(&head, LIMITS)
        .unwrap();
    outward.install(&head).unwrap();
    let current = head.pin().unwrap();
    let usage = || {
        (
            a.bytes(),
            b.bytes(),
            a.live_allocations(),
            b.live_allocations(),
        )
    };
    let before = usage();
    let back = a.plan.plan_handoff(&current).unwrap();
    assert_eq!(
        back.transfer(),
        ResidentTransfer::ViaHost {
            bytes_per_direction: 20,
            peak_staging_bytes: 16
        }
    );
    let back = back.with_replica(&old).unwrap();
    assert_eq!(back.transfer(), ResidentTransfer::Shared { bytes: 20 });
    let pending = back
        .prefetch(&head, ResidentTransferLimits::default())
        .unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("v", ResidentTransferStep::Share(4))
    );
    let pending = pending.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("x", ResidentTransferStep::Share(16))
    );
    pending
        .advance()
        .unwrap()
        .break_value()
        .unwrap()
        .install(&head)
        .unwrap();
    assert_eq!(usage(), before);
    assert_eq!(head.version().unwrap(), *old.version());
    assert!(matches!(
        b.plan.plan_handoff(&old).unwrap().stage(&head, LIMITS),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    drop((current, old, b));
    let next = a
        .plan
        .enqueue(reserve(&head), &[], &mut a.outputs(), &mut vec![])
        .unwrap()
        .finish()
        .unwrap()
        .publish()
        .unwrap()
        .state;
    check_values(&next, &[3., 93., 1., 94.], 4.);
}

#[test]
fn retained_replica_can_supply_a_third_runtime_until_the_head_changes() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("donor-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("donor-b", "growth-target", &group, &spec, 2);
    let (_c, c) = fixture("donor-c", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let old = head.pin().unwrap();
    let saved = b
        .plan
        .plan_handoff(&old)
        .unwrap()
        .stage(&head, LIMITS)
        .unwrap()
        .into_pin()
        .unwrap();
    assert_eq!(saved.version(), old.version());
    let route = || {
        c.plan
            .plan_handoff(&old)
            .unwrap()
            .with_replica(&saved)
            .unwrap()
    };
    assert_eq!(
        route().transfer(),
        ResidentTransfer::ViaHost {
            bytes_per_direction: 20,
            peak_staging_bytes: 16
        }
    );
    assert!(
        route()
            .prefetch(&head, ResidentTransferLimits::default())
            .is_err()
    );
    assert!(matches!(
        c.plan
            .plan_handoff(&old)
            .unwrap()
            .with_replica(&saved.fork().pin().unwrap()),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (40, 20, 0));

    let baseline = c.live_allocations();
    let partial = route()
        .prefetch(&head, LIMITS)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap();
    assert_eq!(
        partial.next_transfer(),
        ("v", ResidentTransferStep::Upload(4))
    );
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (40, 24, 0));
    let partial = partial.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        partial.next_transfer(),
        ("x", ResidentTransferStep::Readback(16))
    );
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (40, 24, 4));
    // Replace A with B at the same epoch. Despite B still being a valid
    // source of bytes, the old plan may no longer move this head.
    b.plan
        .plan_handoff(&old)
        .unwrap()
        .with_replica(&saved)
        .unwrap()
        .stage(&head, ResidentTransferLimits::default())
        .unwrap()
        .install(&head)
        .unwrap();
    assert!(matches!(
        partial.advance(),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    assert_eq!(c.live_allocations(), baseline);
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (40, 24, 4));
    drop(old);
    // The saved pin retains only B. A can release its complete input bank.
    assert_eq!(a.live_allocations(), 0);
    let next = b
        .plan
        .enqueue(reserve(&head), &[], &mut b.outputs(), &mut vec![])
        .unwrap()
        .finish()
        .unwrap()
        .publish()
        .unwrap()
        .state;
    assert!(matches!(
        c.plan.plan_handoff(&next).unwrap().with_replica(&saved),
        Err(SessionError::StateConflict(StateConflict::Stale {
            expected: 0,
            actual: 1
        }))
    ));
    check_values(&saved, &[1., 91., -1., 92.], 2.);
    check_values(&next, &[3., 93., 1., 94.], 4.);
}

#[test]
fn prefetch_budgets_the_full_destination_and_reclaims_cancelled_slots() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("prefetch-source", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("prefetch-target", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let pin = head.pin().unwrap();
    let plan = || b.plan.plan_handoff(&pin).unwrap();
    let limits = ResidentTransferLimits {
        host_staging: 16,
        device_inputs: 20,
    };
    let baseline = b.live_allocations();
    for (host_staging, device_inputs) in [(15, 20), (16, 19)] {
        let error = plan()
            .prefetch(
                &head,
                ResidentTransferLimits {
                    host_staging,
                    device_inputs,
                },
            )
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("16 Host staging bytes and 20 new Device input bytes"),
            "{error}"
        );
    }
    assert!(matches!(
        plan().prefetch(&pin.fork(), limits),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert_eq!(
        (a.bytes(), b.bytes(), b.live_allocations()),
        (20, 0, baseline)
    );

    use ResidentTransferStep::{Readback, Upload};
    let bridge = || {
        let first = plan().prefetch(&head, limits).unwrap();
        let before = (a.bytes(), b.bytes(), b.live_allocations());
        assert_eq!(first.next_transfer(), ("v", Readback(4)));
        let pending = first.advance().unwrap().continue_value().unwrap();
        assert_eq!(pending.next_transfer(), ("v", Upload(4)));
        assert_eq!(
            (a.bytes(), b.bytes(), b.live_allocations()),
            (before.0 + 4, before.1, before.2)
        );
        let host = a.last_destination();
        let pending = pending.advance().unwrap().continue_value().unwrap();
        assert_eq!(b.last_source(), host);
        assert_eq!(pending.next_transfer(), ("x", Readback(16)));
        assert_eq!(
            (a.bytes(), b.bytes(), b.live_allocations()),
            (before.0 + 4, before.1 + 4, before.2 + 1)
        );
        pending
    };
    drop(bridge());
    assert_eq!(
        (a.bytes(), b.bytes(), b.live_allocations()),
        (24, 4, baseline)
    );
    assert_eq!(head.version().unwrap(), *pin.version());

    // Pause immediately before the large upload. Another transfer can use
    // both streams and change the physical source without changing the epoch.
    let other = bridge().advance().unwrap().continue_value().unwrap();
    assert_eq!(other.next_transfer(), ("x", Upload(16)));
    a.plan.stream().ensure_idle().unwrap();
    b.plan.stream().ensure_idle().unwrap();
    let pending = bridge().advance().unwrap().continue_value().unwrap();
    assert_eq!(pending.next_transfer(), ("x", Upload(16)));
    let host = a.last_destination();
    let ready = pending.advance().unwrap().break_value().unwrap();
    assert_eq!(b.last_source(), host);
    assert_eq!(b.live_allocations(), baseline + 3);
    ready.install(&head).unwrap();
    assert_eq!(head.version().unwrap(), *pin.version());
    assert!(matches!(
        other.advance(),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    assert_eq!(
        (a.bytes(), b.bytes(), b.live_allocations()),
        (64, 28, baseline + 2)
    );
    drop(a);
    check_values(&head.pin().unwrap(), &[1., 91., -1., 92.], 2.);
    drop(head);
    assert_eq!(b.live_allocations(), baseline);
    check_values(&pin, &[1., 91., -1., 92.], 2.);
}

#[test]
fn checkpoint_prefetch_yields_without_readback_and_stops_on_replacement() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("saved-source", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("saved-target", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let pin = head.pin().unwrap();
    let saved = pin
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    let source_bytes = a.bytes();
    let baseline = b.live_allocations();
    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 20,
    };
    let route = || {
        b.plan
            .plan_handoff(&pin)
            .unwrap()
            .with_checkpoint(&saved)
            .unwrap()
    };
    assert_eq!(
        route().transfer(),
        ResidentTransfer::Checkpoint { upload_bytes: 20 }
    );
    assert!(
        route()
            .prefetch(
                &head,
                ResidentTransferLimits {
                    device_inputs: 19,
                    ..limits
                }
            )
            .is_err()
    );
    assert_eq!(
        (a.bytes(), b.bytes(), b.live_allocations()),
        (source_bytes, 0, baseline)
    );

    let partial = || {
        let pending = route().prefetch(&head, limits).unwrap();
        assert_eq!(
            pending.next_transfer(),
            ("v", ResidentTransferStep::Upload(4))
        );
        let pending = pending.advance().unwrap().continue_value().unwrap();
        assert_eq!(
            pending.next_transfer(),
            ("x", ResidentTransferStep::Upload(16))
        );
        assert_eq!(
            b.last_source(),
            saved.get().get("v").unwrap().as_bytes().as_ptr() as usize
        );
        assert_eq!(b.live_allocations(), baseline + 1);
        pending
    };
    drop(partial());
    assert_eq!((b.bytes(), b.live_allocations()), (4, baseline));
    let pending = partial();
    // Replace the source representation while keeping its semantic epoch.
    a.plan
        .plan_handoff(&pin)
        .unwrap()
        .stage(&head, Default::default())
        .unwrap()
        .install(&head)
        .unwrap();
    assert!(matches!(
        pending.advance(),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    assert_eq!(
        (a.bytes(), b.bytes(), b.live_allocations()),
        (source_bytes, 8, baseline)
    );

    let current = head.pin().unwrap();
    let ready = b
        .plan
        .plan_handoff(&current)
        .unwrap()
        .with_checkpoint(&saved)
        .unwrap()
        .prefetch(&head, limits)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap()
        .advance()
        .unwrap()
        .break_value()
        .unwrap();
    assert_eq!((a.bytes(), b.bytes()), (source_bytes, 28));
    assert_eq!(
        b.last_source(),
        saved.get().get("x").unwrap().as_bytes().as_ptr() as usize
    );
    drop(saved);
    ready.install(&head).unwrap();
    assert_eq!(head.version().unwrap(), *pin.version());
    check_values(&head.pin().unwrap(), &[1., 91., -1., 92.], 2.);
}

#[test]
fn yielding_prefetch_never_blocks_a_writer_or_copies_after_commit_or_revoke() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("prefetch-writer", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("prefetch-stale", "growth-target", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let baseline = b.live_allocations();
    let pin = head.pin().unwrap();
    let pending = b
        .plan
        .plan_handoff(&pin)
        .unwrap()
        .prefetch(&head, LIMITS)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap();
    let next = a
        .plan
        .enqueue(reserve(&head), &[], &mut a.outputs(), &mut vec![])
        .unwrap()
        .finish()
        .unwrap()
        .publish()
        .unwrap()
        .state;
    assert!(matches!(
        pending.advance(),
        Err(SessionError::StateConflict(StateConflict::Stale {
            expected: 0,
            actual: 1
        }))
    ));
    assert_eq!(
        (a.bytes(), b.bytes(), b.live_allocations()),
        (24, 0, baseline)
    );
    let pending = b
        .plan
        .plan_handoff(&next)
        .unwrap()
        .prefetch(&head, LIMITS)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap();
    head.revoke();
    assert!(matches!(
        pending.advance(),
        Err(SessionError::StateConflict(StateConflict::Revoked))
    ));
    assert_eq!(
        (a.bytes(), b.bytes(), b.live_allocations()),
        (28, 0, baseline)
    );
    check_values(&next, &[3., 93., 1., 94.], 4.);
    check_values(&pin, &[1., 91., -1., 92.], 2.);
}

#[test]
fn growth_yields_between_each_readback_and_upload_under_one_writer() {
    use ResidentTransferStep::{Readback, Upload};
    let (group, spec) = profiles();
    let (_a, a) = fixture("yield-grow-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("yield-grow-b", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let old = head.pin().unwrap();
    let seed = initializer();
    let transfers = [
        ("v", Readback(4), 0, 0, 0),
        ("v", Upload(4), 4, 0, 0),
        ("x", Readback(12), 4, 4, 1),
        ("x", Upload(32), 16, 4, 1),
    ];
    let plan = |ticket| b.plan.plan_transition(ticket, &[change(&seed)]).unwrap();
    for stop in 0..transfers.len() {
        let before = (a.bytes(), b.bytes());
        let writer = reserve(&head);
        let cancel = writer.cancellation();
        let mut pending = plan(writer).prefetch(LIMITS).unwrap();
        for (index, (slot, action, read, sent, allocated)) in transfers.into_iter().enumerate() {
            assert_eq!(pending.next_transfer(), (slot, action));
            assert_eq!((a.bytes(), b.bytes()), (before.0 + read, before.1 + sent));
            assert_eq!(b.live_allocations(), allocated);
            assert!(matches!(
                head.reserve(old.version()),
                Err(StateConflict::Busy)
            ));
            a.plan.stream().ensure_idle().unwrap();
            b.plan.stream().ensure_idle().unwrap();
            if index == stop {
                assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
                let replacement = reserve(&head);
                assert!(matches!(
                    pending.advance(),
                    Err(SessionError::StateConflict(StateConflict::Cancelled))
                ));
                assert_eq!((a.bytes(), b.bytes()), (before.0 + read, before.1 + sent));
                assert_eq!(b.live_allocations(), 0);
                replacement.ensure_active().unwrap();
                break;
            }
            pending = pending.advance().unwrap().continue_value().unwrap();
        }
        head.check_replica_source(&old).unwrap();
    }
    // A retry runs the same transfers to completion without publishing the inputs.
    let inputs = plan(reserve(&head)).stage(LIMITS).unwrap();
    head.check_replica_source(&old).unwrap();
    let step = inputs
        .warmup(&[], &mut b.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap();
    assert_eq!(step.state.version().epoch(), 1);
    check_values(&step.state, &[3., 13., 14., 15., 1., 23., 24., 25.], 4.);
    check_values(&old, &[1., 91., -1., 92.], 2.);
}

#[test]
fn checkpoint_growth_skips_readback_and_drop_releases_the_writer() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("yield-checkpoint-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("yield-checkpoint-b", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let old = head.pin().unwrap();
    let checkpoint = old
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    let seed = initializer();
    let before = a.bytes();
    let writer = reserve(&head);
    let receipt = writer.receipt();
    let pending = b
        .plan
        .plan_transition_from_checkpoint(writer, &checkpoint, &[change(&seed)])
        .unwrap()
        .prefetch(LIMITS)
        .unwrap();
    drop(checkpoint);
    assert_eq!(
        pending.next_transfer(),
        ("v", ResidentTransferStep::Upload(4))
    );
    let pending = pending.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("x", ResidentTransferStep::Upload(32))
    );
    assert_eq!(b.live_allocations(), 1);
    drop(pending);
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!((a.bytes(), b.bytes(), b.live_allocations()), (before, 4, 0));
    head.check_replica_source(&old).unwrap();
    drop(reserve(&head));
}

#[test]
fn growth_binds_destination_order_and_commits_only_after_its_first_fence() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("growth-ready-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("growth-ready-b", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let pin = head.pin().unwrap();
    let fork = pin.fork();
    let seed = initializer();
    let changes = [change(&seed)];
    let plan = || b.plan.plan_transition(reserve(&head), &changes).unwrap();
    assert!(b.plan.plan_handoff(&pin).is_err());
    assert_eq!(
        plan().cost(),
        ResidentTransitionCost {
            shared_bytes: 0,
            readback_bytes: 16,
            upload_bytes: 36,
            peak_staging_bytes: 32,
        }
    );
    for (host, device) in [(31, 36), (32, 35)] {
        let error = plan()
            .stage(ResidentTransferLimits {
                host_staging: host,
                device_inputs: device,
            })
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("32 Host staging bytes"),
            "{error}"
        );
    }
    assert_eq!((a.bytes(), b.bytes()), (20, 0));
    let ready = plan().stage(LIMITS).unwrap();
    assert_eq!((a.bytes(), b.bytes()), (36, 36));
    // The growing slot is last in schema order. The two independent
    // runtimes see the same Host address with different payload lengths.
    assert_ne!(a.last_destination(), 0);
    assert_eq!(a.last_destination(), b.last_source());
    assert_eq!(head.version().unwrap(), *pin.version());
    let step = ready.warmup(&[], &mut b.outputs(), 65536).unwrap();
    assert_eq!(head.version().unwrap(), *pin.version());
    let next = step.publish().unwrap().state;
    assert_eq!(next.version().epoch(), 1);
    check_values(&next, &[3., 13., 14., 15., 1., 23., 24., 25.], 4.);
    drop(a);
    let next = b
        .plan
        .enqueue(reserve(&head), &[], &mut b.outputs(), &mut vec![])
        .unwrap()
        .finish()
        .unwrap()
        .publish()
        .unwrap()
        .state;
    check_values(&next, &[7., 17., 18., 19., 5., 27., 28., 29.], 8.);
    check_values(&fork.pin().unwrap(), &[1., 91., -1., 92.], 2.);
    reserve(&head).restore(&pin).unwrap();
    let staged = plan().stage(LIMITS).unwrap();
    let pending = staged.enqueue(&[], &mut b.outputs(), &mut vec![]).unwrap();
    let restored = head.version().unwrap();
    assert_eq!(restored.epoch(), 3);
    let step = pending.finish().unwrap();
    assert_eq!(head.version().unwrap(), restored);
    let next = step.publish().unwrap().state;
    check_values(&next, &[3., 13., 14., 15., 1., 23., 24., 25.], 4.);
}

#[test]
fn cancellation_drains_the_destination_without_losing_the_source_or_a_new_writer() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("growth-cancel-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("growth-cancel-b", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let pin = head.pin().unwrap();
    let seed = initializer();
    let c = change(&seed);
    let bad = Tensor::from_f32(&[2, 3], &[0.; 6]).unwrap();
    for changes in [
        vec![],
        vec![c, c],
        vec![change(&bad)],
        vec![PrefixResize { live: 3, ..c }],
    ] {
        assert!(b.plan.plan_transition(reserve(&head), &changes).is_err());
    }
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let plan = b.plan.plan_transition(ticket, &[c]).unwrap();
    cancel.cancel();
    assert!(matches!(
        plan.stage(LIMITS),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!((a.bytes(), b.bytes()), (20, 0));
    let baseline = b.live_allocations();
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let pending = b
        .plan
        .plan_transition(ticket, &[c])
        .unwrap()
        .stage(LIMITS)
        .unwrap()
        .enqueue(&[], &mut b.outputs(), &mut vec![])
        .unwrap();
    let pending_allocations = b.live_allocations();
    assert!(pending_allocations > baseline);
    assert_eq!(
        std::thread::spawn(move || cancel.cancel()).join().unwrap(),
        WriteOutcome::Aborted
    );
    assert_eq!(b.live_allocations(), pending_allocations);
    assert!(b.plan.stream().ensure_idle().is_err());
    // Overlap the original source dispatch with the cancelled destination.
    let replacement = a
        .plan
        .enqueue(reserve(&head), &[], &mut a.outputs(), &mut vec![])
        .unwrap();
    let next = replacement.finish().unwrap().publish().unwrap().state;
    assert!(matches!(
        pending.finish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    b.plan.stream().ensure_idle().unwrap();
    assert_eq!(b.live_allocations(), baseline);
    assert_eq!(head.version().unwrap(), *next.version());
    check_values(&next, &[3., 93., 1., 94.], 4.);
    check_values(&pin, &[1., 91., -1., 92.], 2.);
}

#[test]
fn empty_prefix_skips_readback_and_new_inputs_require_exact_scope() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("growth-empty-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("growth-empty-b", "growth-target", &group, &spec, 4);
    let seed = initializer();
    let empty = PrefixResize {
        live: 0,
        ..change(&seed)
    };
    let head = start(&a.plan, &spec);
    let foreign = schema_for(&group);
    let (_c, other) = fixture("growth-empty-c", "growth-target", &group, &foreign, 4);
    assert!(
        other
            .plan
            .plan_transition(reserve(&head), &[empty])
            .is_err()
    );
    assert_eq!(other.bytes(), 0);
    let plan = b.plan.plan_transition(reserve(&head), &[empty]).unwrap();
    assert_eq!(plan.cost().peak_staging_bytes, 32);
    assert_eq!(plan.cost().readback_bytes, 4);
    let step = plan
        .stage(ResidentTransferLimits {
            host_staging: 32,
            ..LIMITS
        })
        .unwrap()
        .warmup(&[], &mut b.outputs(), 65536)
        .unwrap();
    assert_eq!((a.bytes(), b.bytes()), (24, 36));
    let pin = step.publish().unwrap().state;
    check_values(&pin, &[2., 13., 14., 15., 2., 23., 24., 25.], 4.);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Apple Silicon, NXRT_MLX_PLUGIN_PATH and ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1"]
fn mlx_resident_restart_with_no_spare_host_payload() {
    let (group, spec) = profiles();
    let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(20);
    let host = HostTensorAllocator::new(cpu.clone()).unwrap();
    let target = build_plan(mlx_plugin(), &group, &spec, 2, cpu);
    let original = start(&target, &spec);
    let seed = original.pin().unwrap().get().download(&host).unwrap();
    drop(original);
    assert_eq!(governor.used(Tier::Host), 20);
    let restarted = target.start(seed).unwrap();
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(governor.used(Tier::Host), 0);

    let step = target
        .warmup(reserve(&restarted), &[], &mut outputs(&target), 65536)
        .unwrap()
        .publish()
        .unwrap();
    assert_eq!(step.state.version().epoch(), 1);
    check_values(&step.state, &[3., 93., 1., 94.], 4.);
}

#[test]
fn startup_lends_owned_slots_and_quarantines_only_the_unfenced_upload() {
    let (group, spec) = profiles();
    let (_dir, source) = fixture("startup-source", "growth-source", &group, &spec, 2);
    let pin = start(&source.plan, &spec).pin().unwrap();
    for (name, failed) in [("growth-target", false), ("growth-upload-failure", true)] {
        // The source owns 4 + 16 bytes. No spare credit for even the first slot.
        let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(20);
        let host = HostTensorAllocator::new(cpu.clone()).unwrap();
        let label = format!("startup-{name}");
        let (_dest, dst) = fixture_on(&label, name, &group, &spec, 2, cpu);
        let seed = pin.get().download(&host).unwrap();
        let address = seed.get("x").unwrap().as_bytes().as_ptr() as usize;
        assert_eq!(governor.used(Tier::Host), 20);
        let result = dst.plan.start(seed);
        assert_eq!(dst.last_source(), address);
        assert_eq!(dst.bytes(), 20);
        if failed {
            let err = result.err().expect("second upload loses completion");
            assert!(
                matches!(&err, SessionError::ResidentHandoff { slot, .. } if slot == "x"),
                "{err}"
            );
            assert!(dst.plan.stream().ensure_idle().is_err());
        } else {
            let head = result.unwrap();
            let saved = head.pin().unwrap();
            assert_eq!(saved.version().epoch(), 0);
            check_values(&saved, &[1., 91., -1., 92.], 2.);
        }
        drop((dst, host));
        memory.trim_idle(u64::MAX).unwrap();
        let retained = if failed { 16 } else { 0 };
        assert_eq!(governor.used(Tier::Host), retained);
        assert_eq!(manager.process_used(Tier::Host), retained);
    }
}

#[test]
fn eager_transfers_fund_the_largest_bridge_before_copying_the_first_slot() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("eager-source", "growth-source", &group, &spec, 2);
    let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(31);
    let (_b, b) = fixture_on("short-growth", "growth-target", &group, &spec, 4, cpu);
    let head = start(&a.plan, &spec);
    let pin = head.pin().unwrap();
    let seed = initializer();
    let before = (a.bytes(), b.bytes(), b.live_allocations());
    let error = b
        .plan
        .plan_transition(reserve(&head), &[change(&seed)])
        .unwrap()
        .stage(LIMITS)
        .err()
        .unwrap();
    assert!(error.to_string().contains("Host staging"), "{error}");
    // v fits, but x needs a full 32-byte destination even for a 12-byte prefix.
    assert_eq!((a.bytes(), b.bytes(), b.live_allocations()), before);
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(memory.retained_bytes(), 0);
    head.check_replica_source(&pin).unwrap();
    drop(reserve(&head));
}

#[test]
fn paused_growth_consumes_the_shared_host_budget_until_release() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("funded-source", "growth-source", &group, &spec, 2);
    let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(32);
    let (_b, b) = fixture_on("funded-target", "growth-target", &group, &spec, 4, cpu);
    let check = |bytes| {
        assert_eq!(governor.used(Tier::Host), bytes);
        assert_eq!(manager.process_used(Tier::Host), bytes);
        assert_eq!(memory.retained_bytes(), 0);
    };
    let head = start(&a.plan, &spec);
    let pin = head.pin().unwrap();
    let fork = pin.fork();
    let seed = initializer();
    let begin = |head: &ResidentHandle| {
        b.plan
            .plan_transition(reserve(head), &[change(&seed)])
            .unwrap()
            .prefetch(LIMITS)
            .unwrap()
    };
    check(0);
    let paused = begin(&head).advance().unwrap().continue_value().unwrap();
    check(4);
    let paused = paused.advance().unwrap().continue_value().unwrap();
    check(0);
    let paused = paused.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        paused.next_transfer(),
        ("x", ResidentTransferStep::Upload(32))
    );
    // The 12-byte read occupies a full 32-byte destination until upload.
    check(32);
    let before = (a.bytes(), b.bytes(), b.live_allocations());
    let error = begin(&fork)
        .advance()
        .err()
        .expect("the first transfer holds the entire budget");
    assert!(error.to_string().contains("Host staging"), "{error}");
    // A direct cross-runtime import must use the destination's Host
    // authority too. The source has no quota and cannot fund a bypass.
    let error = b
        .plan
        .stream()
        .import_resident(a.plan.stream(), pin.get().get("v").unwrap(), 4)
        .err()
        .expect("direct import must pay for its own bridge");
    assert!(error.to_string().contains("Host staging"), "{error}");
    assert_eq!((a.bytes(), b.bytes(), b.live_allocations()), before);
    check(32);
    drop(paused);
    check(0);
    head.check_replica_source(&pin).unwrap();
    drop(reserve(&head));
    let done = b
        .plan
        .plan_transition(reserve(&fork), &[change(&seed)])
        .unwrap()
        .stage(LIMITS)
        .unwrap();
    check(0);
    let committed = done
        .warmup(&[], &mut b.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap();
    check_values(
        &committed.state,
        &[3., 13., 14., 15., 1., 23., 24., 25.],
        4.,
    );
    check(0);

    // Extend the same stream workspace from 4 to 32 under a hard cap of
    // 32, then read a smaller payload without dropping the capacity charge.
    let stream = b.plan.stream();
    for (slot, capacity) in [("v", 4), ("x", 32), ("v", 32)] {
        stream
            .with_readback(committed.state.get().get(slot).unwrap(), |bytes| {
                assert_eq!(bytes.len(), if slot == "x" { 32 } else { 4 });
                check(capacity);
                assert_eq!(stream.trim_host_staging().unwrap(), 0);
            })
            .unwrap();
        check(capacity);
    }
    assert_eq!(stream.trim_host_staging().unwrap(), 32);
    assert_eq!(stream.trim_host_staging().unwrap(), 0);
    check(0);
}

#[test]
fn quarantine_only_the_runtime_that_lost_a_transfer_or_first_fence() {
    for failure in [
        "growth-read-failure",
        "growth-first-upload-failure",
        "growth-upload-failure",
        "growth-fence-failure",
    ] {
        let (group, spec) = profiles();
        let read = failure == "growth-read-failure";
        let a_label = format!("{failure}-a");
        let b_label = format!("{failure}-b");
        let (_a, a) = fixture(
            &a_label,
            if read { failure } else { "growth-source" },
            &group,
            &spec,
            2,
        );
        let (cpu, manager, governor, _memory) = crate::host_tensor_tests::fixture(32);
        let (_b, b) = fixture_on(
            &b_label,
            if read { "growth-target" } else { failure },
            &group,
            &spec,
            4,
            cpu,
        );
        let head = start(&a.plan, &spec);
        let pin = head.pin().unwrap();
        let seed = initializer();
        let staged = b
            .plan
            .plan_transition(reserve(&head), &[change(&seed)])
            .unwrap()
            .stage(LIMITS);
        if failure == "growth-fence-failure" {
            let pending = staged
                .unwrap()
                .enqueue(&[], &mut b.outputs(), &mut vec![])
                .unwrap();
            let error = pending
                .finish()
                .err()
                .expect("fixture loses its first fence");
            assert!(
                error.to_string().contains("fixture replay fence failed"),
                "{error}"
            );
        } else {
            let error = staged.err().expect("fixture fails during transfer");
            // Failure on the first 4-byte upload retains the entire workspace.
            let failed_slot = if failure == "growth-first-upload-failure" {
                "v"
            } else {
                "x"
            };
            assert!(
                matches!(&error, SessionError::ResidentHandoff { slot, .. } if slot == failed_slot),
                "{error}"
            );
            assert!(error.to_string().contains("quarantined"), "{error}");
        }
        // Only an ambiguous transfer retains its Host bridge. A lost
        // forward fence cannot pin a completed synchronous upload.
        let retained = if failure == "growth-fence-failure" {
            0
        } else {
            32
        };
        assert_eq!(governor.used(Tier::Host), retained);
        assert_eq!(manager.process_used(Tier::Host), retained);
        assert_eq!(head.version().unwrap(), *pin.version());
        assert_eq!(a.plan.stream().ensure_idle().is_err(), read);
        assert_eq!(b.plan.stream().ensure_idle().is_err(), !read);
        if read {
            assert!(
                pin.get()
                    .download(&HostTensorAllocator::standalone())
                    .is_err()
            );
            drop(reserve(&head));
        } else {
            let next = a
                .plan
                .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
                .unwrap()
                .publish()
                .unwrap()
                .state;
            check_values(&next, &[3., 93., 1., 94.], 4.);
            check_values(&pin, &[1., 91., -1., 92.], 2.);
        }
    }
}

// The fixture and CUDA profiles use the same pair of slots. Exercise
// both directions through public cursors, with no extra Host staging.
fn upload_pair(plan: &ResidentFeedbackSession, spec: &TensorStateSpec) -> ResidentHandle {
    let host = StateHandle::new(initial_bundle(spec));
    let pin = host.pin().unwrap();
    let pending = plan
        .plan_upload(&pin)
        .unwrap()
        .prefetch(
            &host,
            ResidentTransferLimits {
                host_staging: 0,
                device_inputs: 20,
            },
        )
        .unwrap();
    assert_eq!(
        pending.next_transfer(),
        ("v", ResidentTransferStep::Upload(4))
    );
    let next = pending.advance().unwrap().continue_value().unwrap();
    assert_eq!(
        next.next_transfer(),
        ("x", ResidentTransferStep::Upload(16))
    );
    let active = next
        .advance()
        .unwrap()
        .break_value()
        .unwrap()
        .take_over(&host)
        .unwrap();
    assert_eq!(host.version(), Err(StateConflict::Revoked));
    assert_eq!(&active.version().unwrap(), pin.version());
    active
}

fn capture_pair(
    head: &ResidentHandle,
    pin: &ResidentPin,
    host: &HostTensorAllocator,
) -> VersionPin<TensorState> {
    let pending = pin.prefetch_checkpoint(head, host, 20).unwrap();
    let next = pending.advance().unwrap().continue_value().unwrap();
    let saved = next.advance().unwrap().break_value().unwrap();
    assert_eq!(pin.version(), saved.version());
    saved
}

#[test]
#[ignore = "requires NVIDIA hardware and a matching trusted NXRT_CUDA_PLUGIN_PATH"]
fn cuda_growth_across_static_profiles() {
    let (group, spec) = profiles();
    let source = build_plan(cuda_plugin(), &group, &spec, 2, test_cpu());
    let target = build_plan(cuda_plugin(), &group, &spec, 4, test_cpu());
    let head = upload_pair(&source, &spec);
    let old = head.pin().unwrap();
    let branch = old.fork();
    let checkpoint = capture_pair(
        &branch,
        &branch.pin().unwrap(),
        &HostTensorAllocator::standalone(),
    );
    drop(source);
    let seed = initializer();
    let next = target
        .plan_transition(reserve(&head), &[change(&seed)])
        .unwrap()
        .stage(LIMITS)
        .unwrap()
        .warmup(&[], &mut outputs(&target), 65536)
        .unwrap()
        .publish()
        .unwrap()
        .state;
    check_values(&next, &[3., 13., 14., 15., 1., 23., 24., 25.], 4.);
    let host = HostTensorAllocator::standalone();
    let pending = target
        .plan_transition_from_checkpoint(reserve(&branch), &checkpoint, &[change(&seed)])
        .unwrap()
        .stage(ResidentTransferLimits {
            host_staging: 32,
            ..LIMITS
        })
        .unwrap()
        .warmup(&[], &mut outputs(&target), 65536)
        .unwrap()
        .prefetch_checkpoint(&host, 36, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert_eq!(pending.next_slot(), ("v", 4));
    let pending = pending.advance().unwrap().continue_value().unwrap();
    assert_eq!(pending.next_slot(), ("x", 32));
    let staged = pending.advance().unwrap().break_value().unwrap();
    assert_eq!(&branch.version().unwrap(), checkpoint.version());
    let (recovered, saved) = staged.publish().unwrap();
    assert_eq!(recovered.state.version(), saved.version());
    assert_eq!(saved.get().get("v").unwrap().to_vec_f32(), [4.]);
    assert_eq!(
        saved.get().get("x").unwrap().to_vec_f32(),
        [3., 13., 14., 15., 1., 23., 24., 25.]
    );
    check_values(
        &recovered.state,
        &[3., 13., 14., 15., 1., 23., 24., 25.],
        4.,
    );
    check_values(&old, &[1., 91., -1., 92.], 2.);
}

#[test]
fn a_later_lost_fence_cannot_replace_a_healthy_head_with_quarantined_storage() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("growth-late-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("growth-late-b", "growth-late-failure", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let pin = head.pin().unwrap();
    let branch = pin.fork();
    let seed = initializer();
    let run = |head| {
        b.plan
            .plan_transition(reserve(head), &[change(&seed)])
            .unwrap()
            .stage(LIMITS)
            .unwrap()
            .warmup(&[], &mut b.outputs(), 65536)
    };
    let waiting = pin.fork();
    let pending = b
        .plan
        .plan_transition(reserve(&waiting), &[change(&seed)])
        .unwrap()
        .prefetch(LIMITS)
        .unwrap();
    let ready = run(&head).unwrap();
    let error = run(&branch).err().unwrap();
    assert!(
        error.to_string().contains("fixture replay fence failed"),
        "{error}"
    );
    let before = a.bytes();
    let error = pending.advance().err().unwrap();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(a.bytes(), before);
    drop(reserve(&waiting));
    let error = ready.publish().err().unwrap();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(head.version().unwrap(), *pin.version());
    check_values(&head.pin().unwrap(), &[1., 91., -1., 92.], 2.);
    drop(reserve(&head));
}

#[test]
fn incremental_checkpoint_refunds_incomplete_slots_and_stops_on_rebind() {
    let (group, spec) = profiles();
    let (_dir, f) = fixture("capture-rebind", "growth-source", &group, &spec, 2);
    let head = start(&f.plan, &spec);
    let pin = head.pin().unwrap();
    let before = f.bytes();
    let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(20);
    let host = HostTensorAllocator::new(cpu).unwrap();
    assert_eq!(pin.get().checkpoint_bytes().unwrap(), 20);
    let error = pin.prefetch_checkpoint(&head, &host, 19).err().unwrap();
    assert!(
        error.to_string().contains("20 retained Host bytes"),
        "{error}"
    );
    assert!(matches!(
        pin.prefetch_checkpoint(&pin.fork(), &host, 20),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert_eq!(f.bytes(), before);
    let assert_released = || {
        assert_eq!(memory.retained_bytes(), 0);
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    };
    assert_released();
    let partial = || {
        let pending = pin.prefetch_checkpoint(&head, &host, 20).unwrap();
        assert_eq!(pending.next_slot(), ("v", 4));
        let pending = pending.advance().unwrap().continue_value().unwrap();
        assert_eq!(pending.next_slot(), ("x", 16));
        assert_eq!(governor.used(Tier::Host), 4);
        f.plan.stream().ensure_idle().unwrap();
        pending
    };
    drop(partial());
    assert_released();
    let pending = partial();
    f.plan
        .plan_handoff(&pin)
        .unwrap()
        .stage(&head, Default::default())
        .unwrap()
        .install(&head)
        .unwrap();
    assert_eq!(&head.version().unwrap(), pin.version());
    assert!(matches!(
        pending.advance(),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    assert_released();
    assert_eq!(f.bytes(), before + 8);

    let current = head.pin().unwrap();
    let pending = current
        .prefetch_checkpoint(&head, &host, 20)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap();
    head.revoke();
    assert!(matches!(
        pending.advance(),
        Err(SessionError::StateConflict(StateConflict::Revoked))
    ));
    assert_eq!(f.bytes(), before + 12);
    assert_released();
    // A retained snapshot remains usable for an intentional historical read.
    let saved = pin.host_checkpoint(&host, 20).unwrap();
    assert_eq!(saved.version(), pin.version());
    assert_eq!(saved.get().get("v").unwrap().to_vec_f32(), [2.]);
}

#[test]
fn incremental_checkpoint_follows_one_version_through_host_takeover() {
    let (group, spec) = profiles();
    let (_dir, f) = fixture("capture-commit", "growth-source", &group, &spec, 2);
    let head = upload_pair(&f.plan, &spec);
    let pin = head.pin().unwrap();
    let host = HostTensorAllocator::standalone();
    let pending = pin
        .prefetch_checkpoint(&head, &host, 20)
        .unwrap()
        .advance()
        .unwrap()
        .continue_value()
        .unwrap();
    // No writer is held across the yield. The stale cursor must not issue
    // its second read or return a checkpoint for the new epoch.
    let next = f
        .plan
        .warmup(reserve(&head), &[], &mut f.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap()
        .state;
    let before = f.bytes();
    assert!(matches!(
        pending.advance(),
        Err(SessionError::StateConflict(StateConflict::Stale {
            expected: 0,
            actual: 1
        }))
    ));
    assert_eq!(f.bytes(), before);
    let saved = capture_pair(&head, &next, &host);
    assert_eq!(f.bytes(), before + 20);
    assert_eq!(
        f.last_destination(),
        saved.get().get("x").unwrap().as_bytes().as_ptr() as usize
    );
    let mut cpu = host_profile(&group, &spec, 2);
    let active = cpu.take_over_checkpoint(&head, &saved).unwrap();
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    drop((head, pin, next, f, host));
    let resumed = cpu
        .run(active.reserve(saved.version()).unwrap(), &[])
        .unwrap();
    assert_eq!(resumed.state.version().epoch(), 2);
    assert_eq!(resumed.state.get().get("v").unwrap().to_vec_f32(), [8.]);
    assert_eq!(
        resumed.state.get().get("x").unwrap().to_vec_f32(),
        [7., 97., 5., 98.]
    );
}

#[test]
fn checkpoint_reads_directly_into_governed_host_storage() {
    let (group, spec) = profiles();
    let (_dir, f) = fixture("checkpoint-direct", "growth-source", &group, &spec, 2);
    let head = start(&f.plan, &spec);
    let base = head.pin().unwrap();
    let before = f.bytes();
    let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(20);
    let host = HostTensorAllocator::new(cpu).unwrap();
    let saved = base.host_checkpoint(&host, 20).unwrap();
    assert_eq!(f.bytes(), before + 20);
    let x = saved.get().get("x").unwrap();
    assert_eq!(
        f.last_destination(),
        x.try_as_host_bytes().unwrap().as_ptr() as usize
    );
    for slot in ["x", "v"] {
        assert!(
            saved
                .get()
                .get(slot)
                .unwrap()
                .managed_allocation_identity()
                .is_some()
        );
    }
    assert_eq!(governor.used(Tier::Host), 20);
    assert_eq!(manager.process_used(Tier::Host), 20);
    drop((head, base, f, host));
    assert_eq!(x.to_vec_f32(), [1., 91., -1., 92.]);
    assert_eq!(saved.get().get("v").unwrap().to_vec_f32(), [2.]);
    drop(saved);
    // Successful adoption keeps normal pooling. Only abandoned reservations
    // and aborted pending tensors require immediate backing release.
    assert_eq!(memory.retained_bytes(), 20);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn refused_host_allocation_releases_partial_checkpoint_and_allows_retry() {
    let (group, spec) = profiles();
    let (_dir, f) = fixture("checkpoint-pressure", "growth-source", &group, &spec, 2);
    let head = start(&f.plan, &spec);
    let base = head.version().unwrap();
    let (cpu, manager, governor, _memory) = crate::host_tensor_tests::fixture(19);
    let host = HostTensorAllocator::new(cpu).unwrap();
    let before = f.bytes();
    let pin = head.pin().unwrap();
    let error = pin
        .host_checkpoint(&host, 20)
        .err()
        .expect("unfunded snapshot");
    assert!(
        matches!(&error, SessionError::ResidentHandoff { slot, .. } if slot == "x"),
        "{error}"
    );
    assert_eq!(f.bytes(), before, "snapshot read before complete funding");
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    drop(pin);
    let ready = |ticket| f.plan.warmup(ticket, &[], &mut f.outputs(), 65536).unwrap();
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let error = ready(ticket)
        .publish_with_checkpoint(&host, 20, |_| Ok(StateDecision::Publish))
        .err()
        .expect("second slot exceeds actual Host funding");
    assert!(
        matches!(&error, SessionError::ResidentHandoff { slot, .. } if slot == "x"),
        "{error}"
    );
    assert_eq!(f.bytes(), before, "candidate read before complete funding");
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!(head.version().unwrap(), base);
    f.plan.stream().ensure_idle().unwrap();
    let (step, saved) = ready(reserve(&head))
        .publish_with_checkpoint(&HostTensorAllocator::standalone(), 20, |_| {
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    assert_eq!(step.state.version(), saved.version());
    assert_eq!(
        saved.get().get("x").unwrap().to_vec_f32(),
        [3., 93., 1., 94.]
    );
}

#[test]
fn upload_releases_the_pin_only_after_proven_completion() {
    let (group, spec) = profiles();
    let (_s, source) = fixture("retained-source", "growth-source", &group, &spec, 2);
    let base = start(&source.plan, &spec).pin().unwrap();
    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 20,
    };
    for (name, failed) in [("growth-target", false), ("growth-upload-failure", true)] {
        let label = format!("retained-{name}");
        let (_d, dst) = fixture(&label, name, &group, &spec, 2);
        let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(20);
        let host = HostTensorAllocator::new(cpu).unwrap();
        let saved = base.host_checkpoint(&host, 20).unwrap();
        let result = dst.plan.upload_checkpoint(&saved, limits);
        assert_eq!(
            dst.last_source(),
            saved.get().get("x").unwrap().as_bytes().as_ptr() as usize
        );
        assert_eq!(dst.bytes(), 20);
        assert_eq!(
            saved.get().get("x").unwrap().to_vec_f32(),
            [1., 91., -1., 92.]
        );
        drop((saved, host));
        memory.trim_idle(u64::MAX).unwrap();
        if failed {
            let error = result.err().unwrap();
            assert!(
                matches!(&error, SessionError::ResidentHandoff { slot, .. } if slot == "x"),
                "{error}"
            );
            assert!(dst.plan.stream().ensure_idle().is_err());
            drop(dst);
            // The Host version is one immutable bundle. An uncertain
            // upload keeps its backing alive after every caller drops it.
            assert_eq!(governor.used(Tier::Host), 20);
            assert_eq!(manager.process_used(Tier::Host), 20);
        } else {
            let uploaded = result.unwrap();
            assert_eq!(governor.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
            assert_eq!(uploaded.version(), base.version());
            check_values(&uploaded, &[1., 91., -1., 92.], 2.);
        }
    }
}

#[test]
fn checkpoint_growth_uploads_unchanged_fields_from_the_same_pin() {
    let group = SharedWeightGroup::new("checkpoint-growth");
    // Put the unchanged scalar last so the C fixture exposes its address.
    let mut slots = profile_slots();
    slots.reverse();
    let spec = TensorStateSpec::new(&group, slots).unwrap();
    let (_a, a) = fixture("grow-direct-source", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("grow-direct-destination", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let saved = head
        .pin()
        .unwrap()
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    let seed = initializer();
    let staged = b
        .plan
        .plan_transition_from_checkpoint(reserve(&head), &saved, &[change(&seed)])
        .unwrap()
        .stage(LIMITS)
        .unwrap();
    assert_eq!(
        b.last_source(),
        saved.get().get("v").unwrap().as_bytes().as_ptr() as usize
    );
    assert_eq!(b.bytes(), 36);
    drop(saved);
    let step = staged
        .warmup(&[], &mut b.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap();
    check_values(&step.state, &[3., 13., 14., 15., 1., 23., 24., 25.], 4.);
}

#[test]
fn checkpoint_repairs_a_lost_fence_without_replaying_the_committed_step() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("repair-source", "growth-late-failure", &group, &spec, 2);
    let original_layout = Rc::downgrade(&a.plan.layout);
    let head = start(&a.plan, &spec);
    let run = |f: &Fixture, head| f.plan.warmup(reserve(head), &[], &mut f.outputs(), 65536);
    let first = run(&a, &head).unwrap().publish().unwrap().state;
    let host = HostTensorAllocator::standalone();
    let bytes = a.bytes();
    let denied = first.host_checkpoint(&host, 19).err().unwrap();
    assert!(
        denied
            .to_string()
            .contains("20 retained Host bytes, limit 19"),
        "{denied}"
    );
    assert_eq!(a.bytes(), bytes);
    let checkpoint = first.host_checkpoint(&host, 20).unwrap();
    assert_eq!(a.bytes(), bytes + 20);
    assert_eq!(checkpoint.version(), first.version());
    let error = run(&a, &head).err().unwrap();
    assert!(
        error.to_string().contains("fixture replay fence failed"),
        "{error}"
    );
    assert!(first.get().download(&host).is_err());
    drop(a);

    // The destination is a separate compiled runtime. Reject a wrong
    // lineage or insufficient Device budget before its first transfer.
    let (_b, b) = fixture("repair-target", "growth-target", &group, &spec, 2);
    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 20,
    };
    assert!(matches!(
        b.plan.stage_repair(&first.fork(), &checkpoint, limits),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    let error = b
        .plan
        .stage_repair(
            &head,
            &checkpoint,
            ResidentTransferLimits {
                device_inputs: 19,
                ..limits
            },
        )
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("0 Host staging bytes and 20 new Device input bytes"),
        "{error}"
    );
    assert_eq!(b.bytes(), 0);
    let repair = b.plan.stage_repair(&head, &checkpoint, limits).unwrap();
    assert_eq!(b.bytes(), 20);
    assert_eq!(
        b.last_source(),
        checkpoint.get().get("x").unwrap().as_bytes().as_ptr() as usize
    );
    assert!(head.pin().unwrap().get().download(&host).is_err());
    repair.install(&head).unwrap();
    assert_eq!(head.version().unwrap(), *first.version());
    assert!(first.get().download(&host).is_err());
    drop(first);
    assert!(original_layout.upgrade().is_none());
    check_values(&head.pin().unwrap(), &[3., 93., 1., 94.], 4.);

    // Compare the next commit with uninterrupted execution from the seed.
    let control = start(&b.plan, &spec);
    run(&b, &control).unwrap().publish().unwrap();
    for handle in [&control, &head] {
        let next = run(&b, handle).unwrap().publish().unwrap().state;
        assert_eq!(next.version().epoch(), 2);
        check_values(&next, &[7., 97., 5., 98.], 8.);
    }
    let before = b.bytes();
    assert!(matches!(
        b.plan.stage_repair(&head, &checkpoint, limits),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert_eq!(b.bytes(), before);
}

#[test]
fn standby_can_grow_after_fence_loss_without_installing_an_intermediate_bank() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("grow-failed", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("grow-standby", "growth-target", &group, &spec, 2);
    let (_c, c) = fixture("grow-larger", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let initial = head.pin().unwrap();
    let run = || a.plan.warmup(reserve(&head), &[], &mut a.outputs(), 65536);
    let first = run().unwrap().publish().unwrap().state;
    let saved = b
        .plan
        .plan_handoff(&first)
        .unwrap()
        .stage(&head, LIMITS)
        .unwrap()
        .into_pin()
        .unwrap();
    assert!(
        run()
            .err()
            .unwrap()
            .to_string()
            .contains("fixture replay fence failed")
    );
    let failed_bytes = a.bytes();
    let seed = initializer();
    let changes = [change(&seed)];
    let grow = |ticket, source: &ResidentPin| {
        c.plan
            .plan_transition_from_replica(ticket, source, &changes)
    };
    assert!(matches!(
        grow(reserve(&head), &initial),
        Err(SessionError::StateConflict(StateConflict::Stale {
            expected: 0,
            actual: 1
        }))
    ));
    assert!(matches!(
        grow(reserve(&first.fork()), &saved),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert!(
        grow(reserve(&head), &saved)
            .unwrap()
            .stage(ResidentTransferLimits {
                host_staging: 31,
                ..LIMITS
            })
            .is_err()
    );
    assert_eq!((b.bytes(), c.bytes()), (20, 0));

    let writer = reserve(&head);
    let cancel = writer.cancellation();
    let staged = grow(writer, &saved).unwrap().stage(LIMITS).unwrap();
    let pending = staged.enqueue(&[], &mut c.outputs(), &mut vec![]).unwrap();
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let writer = reserve(&head);
    let receipt = writer.receipt();
    let retry = grow(writer, &saved).unwrap();
    drop(saved);
    assert!(matches!(
        pending.finish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!(c.live_allocations(), 0);
    head.check_replica_source(&first).unwrap();
    assert_eq!(
        retry.cost(),
        ResidentTransitionCost {
            shared_bytes: 0,
            readback_bytes: 16,
            upload_bytes: 36,
            peak_staging_bytes: 32,
        }
    );
    let step = retry
        .stage(LIMITS)
        .unwrap()
        .warmup(&[], &mut c.outputs(), 65536)
        .unwrap();
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (failed_bytes, 52, 72));
    assert_eq!(b.live_allocations(), 0);
    head.check_replica_source(&first).unwrap();
    let next = step.publish().unwrap().state;
    assert_eq!(next.version().epoch(), 2);
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(next.version().clone()))
    );
    check_values(&next, &[7., 15., 16., 17., 5., 25., 26., 27.], 8.);
}

#[test]
fn checkpoint_grows_directly_after_a_lost_fence_and_only_commits_the_next_step() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("recover-grow-a", "growth-late-failure", &group, &spec, 2);
    let (_b, b) = fixture("recover-grow-b", "growth-target", &group, &spec, 4);
    let host = HostTensorAllocator::standalone();
    let head = start(&a.plan, &spec);
    let stale = head.pin().unwrap().host_checkpoint(&host, 20).unwrap();
    let run = || a.plan.warmup(reserve(&head), &[], &mut a.outputs(), 65536);
    let first = run().unwrap().publish().unwrap().state;
    let saved = first.host_checkpoint(&host, 20).unwrap();
    let error = run().err().unwrap();
    assert!(
        error.to_string().contains("fixture replay fence failed"),
        "{error}"
    );
    assert!(first.get().download(&host).is_err());
    let source_bytes = a.bytes();
    let seed = initializer();
    let changes = [change(&seed)];
    let plan = |ticket| {
        b.plan
            .plan_transition_from_checkpoint(ticket, &saved, &changes)
            .unwrap()
    };
    let limits = ResidentTransferLimits {
        host_staging: 32,
        device_inputs: 36,
    };
    assert!(matches!(
        b.plan
            .plan_transition_from_checkpoint(reserve(&head), &stale, &changes),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert!(matches!(
        b.plan
            .plan_transition_from_checkpoint(reserve(&first.fork()), &saved, &changes),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert!(b.plan.stage_repair(&head, &saved, LIMITS).is_err());
    assert_eq!(
        plan(reserve(&head)).cost(),
        ResidentTransitionCost {
            shared_bytes: 0,
            readback_bytes: 0,
            upload_bytes: 36,
            peak_staging_bytes: 32,
        }
    );
    for (host_staging, device_inputs) in [(31, 36), (32, 35)] {
        let error = plan(reserve(&head))
            .stage(ResidentTransferLimits {
                host_staging,
                device_inputs,
            })
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("32 Host staging bytes and 36 new Device input bytes"),
            "{error}"
        );
    }
    assert_eq!(b.bytes(), 0);

    let writer = reserve(&head);
    let receipt = writer.receipt();
    let pending = plan(writer)
        .stage(limits)
        .unwrap()
        .enqueue(&[], &mut b.outputs(), &mut vec![])
        .unwrap();
    assert_eq!(b.bytes(), 36);
    assert_eq!(head.version().unwrap(), *saved.version());
    let ready = pending.finish().unwrap();
    assert_eq!(head.version().unwrap(), *saved.version());
    let step = ready.publish().unwrap();
    assert_eq!(step.state.version().epoch(), 2);
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(step.state.version().clone()))
    );
    assert_eq!(a.bytes(), source_bytes);
    assert_eq!(b.bytes(), 36);

    // Same cut and live rows on the Native CPU reference. No padding
    // from the old profile survives, and the carry advances exactly once.
    let control = host_profile(&group, &spec, 4)
        .plan_resize(saved.get(), &changes)
        .unwrap()
        .stage(&[], 32)
        .unwrap()
        .state;
    let actual = step.state.get().download(&host).unwrap();
    for name in ["x", "v"] {
        assert_eq!(
            actual.get(name).unwrap().to_vec_f32(),
            control.get(name).unwrap().to_vec_f32()
        );
    }
    assert_eq!(
        actual.get("x").unwrap().to_vec_f32(),
        [7., 15., 16., 17., 5., 25., 26., 27.]
    );
    assert_eq!(actual.get("v").unwrap().to_vec_f32(), [8.]);
}

#[test]
fn checkpoint_growth_retries_after_target_upload_failure_and_cancelled_dispatch() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("retry-grow-a", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("retry-grow-b", "growth-upload-failure", &group, &spec, 4);
    let (_c, c) = fixture("retry-grow-c", "growth-target", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let saved = head
        .pin()
        .unwrap()
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    let source_bytes = a.bytes();
    let seed = initializer();
    let changes = [change(&seed)];
    let writer = reserve(&head);
    let receipt = writer.receipt();
    let failure = b
        .plan
        .plan_transition_from_checkpoint(writer, &saved, &changes)
        .unwrap()
        .stage(LIMITS)
        .err()
        .unwrap();
    assert!(
        matches!(&failure, SessionError::ResidentHandoff {slot, ..} if slot == "x"),
        "{failure}"
    );
    assert!(failure.to_string().contains("quarantined"), "{failure}");
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!(head.version().unwrap(), *saved.version());

    let baseline = c.live_allocations();
    let writer = reserve(&head);
    let cancel = writer.cancellation();
    let pending = c
        .plan
        .plan_transition_from_checkpoint(writer, &saved, &changes)
        .unwrap()
        .stage(LIMITS)
        .unwrap()
        .enqueue(&[], &mut c.outputs(), &mut vec![])
        .unwrap();
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let retry = c
        .plan
        .plan_transition_from_checkpoint(reserve(&head), &saved, &changes)
        .unwrap();
    drop(saved);
    assert!(c.live_allocations() > baseline);
    assert!(matches!(
        pending.finish(),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!(c.live_allocations(), baseline);
    let next = retry
        .stage(LIMITS)
        .unwrap()
        .warmup(&[], &mut c.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap();
    assert_eq!(next.state.version().epoch(), 1);
    check_values(&next.state, &[3., 13., 14., 15., 1., 23., 24., 25.], 4.);
    assert_eq!(a.bytes(), source_bytes);
}

#[test]
fn checkpoint_rejects_partial_repairs_and_superseded_placements() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("repair-live", "growth-source", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let base = head.pin().unwrap();
    let snapshot = base
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    let (_b, b) = fixture("repair-fail", "growth-upload-failure", &group, &spec, 2);
    let err = b.plan.stage_repair(&head, &snapshot, LIMITS).err().unwrap();
    assert!(
        matches!(&err, SessionError::ResidentHandoff { slot, .. } if slot == "x"),
        "{err}"
    );
    assert!(b.plan.stream().ensure_idle().is_err());
    check_values(&head.pin().unwrap(), &[1., 91., -1., 92.], 2.);

    let (_c, c) = fixture("repair-other", "growth-target", &group, &spec, 4);
    assert!(c.plan.stage_repair(&head, &snapshot, LIMITS).is_err());
    assert_eq!(c.bytes(), 0);
    let (_d, d) = fixture("repair-good", "growth-target", &group, &spec, 2);
    let baseline = d.live_allocations();
    let late = d.plan.stage_repair(&head, &snapshot, LIMITS).unwrap();
    a.plan
        .plan_handoff(&base)
        .unwrap()
        .stage(&head, LIMITS)
        .unwrap()
        .install(&head)
        .unwrap();
    assert!(matches!(
        late.install(&head),
        Err(SessionError::StateConflict(StateConflict::Replaced))
    ));
    assert_eq!(d.live_allocations(), baseline);
    let later = d.plan.stage_repair(&head, &snapshot, LIMITS).unwrap();
    let next = a
        .plan
        .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap()
        .state;
    assert!(matches!(
        later.install(&head),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert_eq!(head.version().unwrap(), *next.version());
    check_values(&head.pin().unwrap(), &[3., 93., 1., 94.], 4.);
    assert_eq!(d.live_allocations(), baseline);
}

#[test]
fn failed_checkpoint_capture_identifies_the_unreadable_slot() {
    let (group, spec) = profiles();
    let (_dir, a) = fixture("repair-read", "growth-read-failure", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let base = head.pin().unwrap();
    let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(24);
    let host = HostTensorAllocator::new(cpu).unwrap();
    // A reservation owns its destination, but grants no future permission
    // to submit a read if this stream loses a fence in the meantime.
    let pending = a
        .plan
        .stream()
        .reserve_readback_in(base.get().get("v").unwrap(), host.provider(), None)
        .unwrap();
    assert_eq!(governor.used(Tier::Host), 4);
    a.plan.stream().ensure_idle().unwrap();
    let error = base
        .host_checkpoint(&host, 20)
        .err()
        .expect("the second slot lost its readback");
    assert!(
        matches!(&error, SessionError::ResidentHandoff { slot, .. } if slot == "x"),
        "{error}"
    );
    assert!(error.to_string().contains("quarantined"), "{error}");
    assert_eq!(head.version().unwrap(), *base.version());
    assert!(a.plan.stream().ensure_idle().is_err());
    assert_eq!(governor.used(Tier::Host), 20);
    let before = a.bytes();
    let err = pending().expect_err("lost fence must stop the reserved read");
    assert!(err.to_string().contains("Quarantined"), "{err}");
    assert_eq!(a.bytes(), before);
    // Release the completed first destination. Only the uncertain transfer
    // retains its 16-byte destination and funding in runtime quarantine.
    drop((base, head, a, host));
    assert_eq!(memory.retained_bytes(), 0);
    assert_eq!(governor.used(Tier::Host), 16);
    assert_eq!(manager.process_used(Tier::Host), 16);
}

#[test]
fn checkpoint_cancellation_retires_even_the_last_completed_destination() {
    let (group, spec) = profiles();
    let (_dir, f) = fixture("checkpoint-cancel", "growth-source", &group, &spec, 2);
    let head = start(&f.plan, &spec);
    let base = head.pin().unwrap();
    let (cpu, manager, governor, _memory) = crate::host_tensor_tests::fixture(20);
    let host = HostTensorAllocator::new(cpu).unwrap();
    for completed in [0, 4, 20] {
        let ticket = reserve(&head);
        let cancellation = ticket.cancellation();
        let before = f.bytes();
        let result = base.get().download_checked(&host, || {
            if governor.used(Tier::Host) == 20 && f.bytes() - before == completed {
                cancellation.cancel();
            }
            ticket.ensure_active()?;
            Ok(())
        });
        assert!(matches!(
            result,
            Err(SessionError::StateConflict(StateConflict::Cancelled))
        ));
        assert_eq!(f.bytes(), before + completed);
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(&head.version().unwrap(), base.version());
        f.plan.stream().ensure_idle().unwrap();
    }
}

#[test]
fn candidate_checkpoint_keeps_every_read_private_and_refunds_on_abort() {
    let (group, spec) = profiles();
    let (_dir, f) = fixture("checkpoint-yield", "growth-source", &group, &spec, 2);
    let head = start(&f.plan, &spec);
    let base = head.pin().unwrap();
    let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(20);
    let host = HostTensorAllocator::new(cpu).unwrap();
    let decisions = std::cell::Cell::new(0);
    let begin = |ticket| {
        f.plan
            .warmup(ticket, &[], &mut f.outputs(), 65536)
            .unwrap()
            .prefetch_checkpoint(&host, 20, |_| {
                decisions.set(decisions.get() + 1);
                Ok(StateDecision::Publish)
            })
            .unwrap()
            .unwrap()
    };
    for (attempt, (stop, cancel)) in [(0, true), (1, false), (1, true), (2, false), (2, true)]
        .into_iter()
        .enumerate()
    {
        let ticket = reserve(&head);
        let receipt = ticket.receipt();
        let cancellation = ticket.cancellation();
        let before = f.bytes();
        let pending = begin(ticket);
        let paused = |bytes| {
            assert_eq!(decisions.get(), attempt + 1);
            assert_eq!(f.bytes(), before + bytes);
            assert_eq!(governor.used(Tier::Host), bytes as u64);
            assert!(receipt.outcome().is_none());
            f.plan.stream().ensure_idle().unwrap();
            head.check_replica_source(&base).unwrap();
            assert!(matches!(
                head.reserve(base.version()),
                Err(StateConflict::Busy)
            ));
        };
        assert_eq!(pending.next_slot(), ("v", 4));
        paused(0);
        if stop == 0 {
            cancellation.cancel();
            assert!(matches!(
                pending.advance(),
                Err(SessionError::StateConflict(StateConflict::Cancelled))
            ));
        } else {
            let pending = pending.advance().unwrap().continue_value().unwrap();
            paused(4);
            assert_eq!(pending.next_slot(), ("x", 16));
            match (stop, cancel) {
                (1, false) => drop(pending),
                (1, true) => {
                    cancellation.cancel();
                    let retry = reserve(&head);
                    assert!(matches!(
                        pending.advance(),
                        Err(SessionError::StateConflict(StateConflict::Cancelled))
                    ));
                    retry.ensure_active().unwrap();
                }
                _ => {
                    let staged = pending.advance().unwrap().break_value().unwrap();
                    paused(20);
                    if cancel {
                        std::thread::spawn(move || cancellation.cancel())
                            .join()
                            .unwrap();
                        let retry = reserve(&head);
                        assert!(matches!(
                            staged.publish(),
                            Err(SessionError::StateConflict(StateConflict::Cancelled))
                        ));
                        retry.ensure_active().unwrap();
                    } else {
                        drop(staged);
                    }
                }
            }
        }
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        assert_eq!(f.bytes(), before + [0, 4, 20][stop]);
        assert_eq!(f.live_allocations(), 2);
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(memory.retained_bytes(), 0);
        head.check_replica_source(&base).unwrap();
    }
    let pending = begin(reserve(&head))
        .advance()
        .unwrap()
        .continue_value()
        .unwrap();
    let staged = pending.advance().unwrap().break_value().unwrap();
    let before = f.bytes();
    let (step, pin) = staged.publish().unwrap();
    assert_eq!(decisions.get(), 6);
    assert_eq!(f.bytes(), before);
    assert_eq!(step.state.version(), pin.version());
    assert_eq!(pin.version().epoch(), 1);
    assert_eq!(pin.get().get("v").unwrap().to_vec_f32(), [4.]);
    assert_eq!(pin.get().get("x").unwrap().to_vec_f32(), [3., 93., 1., 94.]);
    assert_eq!(
        f.last_destination(),
        pin.get()
            .get("x")
            .unwrap()
            .try_as_host_bytes()
            .unwrap()
            .as_ptr() as usize
    );
    check_values(&step.state, &[3., 93., 1., 94.], 4.);
}

#[test]
fn staged_checkpoint_rechecks_device_health_before_commit() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("checkpoint-old", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("checkpoint-loss", "growth-late-failure", &group, &spec, 4);
    let head = start(&a.plan, &spec);
    let original = head.pin().unwrap();
    let seed = initializer();
    let run = |ticket| {
        b.plan
            .plan_transition(ticket, &[change(&seed)])
            .unwrap()
            .stage(LIMITS)
            .unwrap()
            .warmup(&[], &mut b.outputs(), 65536)
    };
    let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(36);
    let host = HostTensorAllocator::new(cpu).unwrap();
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let pending = run(ticket)
        .unwrap()
        .prefetch_checkpoint(&host, 36, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    let pending = pending.advance().unwrap().continue_value().unwrap();
    let staged = pending.advance().unwrap().break_value().unwrap();
    assert_eq!(governor.used(Tier::Host), 36);
    let branch = original.fork();
    let err = run(reserve(&branch)).err().unwrap();
    assert!(
        err.to_string().contains("fixture replay fence failed"),
        "{err}"
    );
    let error = staged.publish().err().unwrap();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(memory.retained_bytes(), 0);
    head.check_replica_source(&original).unwrap();
    let retry = a
        .plan
        .warmup(reserve(&head), &[], &mut a.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap();
    check_values(&retry.state, &[3., 93., 1., 94.], 4.);
}

#[test]
fn checkpoint_decision_veto_budget_and_cancellation_precede_any_state_copy() {
    let (group, spec) = profiles();
    let (_dir, f) = fixture("commit-check", "growth-source", &group, &spec, 2);
    let head = start(&f.plan, &spec);
    let base = head.version().unwrap();
    let host = HostTensorAllocator::standalone();
    let ready = |ticket| f.plan.warmup(ticket, &[], &mut f.outputs(), 65536).unwrap();
    let before = f.bytes();
    assert!(
        ready(reserve(&head))
            .publish_with_checkpoint(&host, 0, |_| Ok(StateDecision::Abort))
            .unwrap()
            .is_none()
    );
    let error = ready(reserve(&head))
        .publish_with_checkpoint(&host, 19, |_| Ok(StateDecision::Publish))
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("20 retained Host bytes, limit 19"),
        "{error}"
    );
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let result = ready(ticket).publish_with_checkpoint(&host, 20, |_| {
        cancel.cancel();
        Ok(StateDecision::Publish)
    });
    assert!(matches!(
        result,
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!(f.bytes(), before);
    assert_eq!(head.version().unwrap(), base);
    check_values(&head.pin().unwrap(), &[1., 91., -1., 92.], 2.);
}

#[test]
fn growth_publishes_only_with_a_complete_recoverable_successor() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("commit-before", "growth-source", &group, &spec, 2);
    let head = start(&a.plan, &spec);
    let base = head.pin().unwrap();
    let host = HostTensorAllocator::standalone();
    let seed = initializer();
    let changes = [change(&seed)];
    let grow = |f: &Fixture, ticket| {
        f.plan
            .plan_transition(ticket, &changes)
            .unwrap()
            .stage(LIMITS)
            .unwrap()
            .warmup(&[], &mut f.outputs(), 65536)
            .unwrap()
    };

    // The two uploads succeed. The second candidate slot loses its readback.
    let (_b, b) = fixture("commit-broken", "growth-read-failure", &group, &spec, 4);
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let err = grow(&b, ticket)
        .publish_with_checkpoint(&host, 36, |_| Ok(StateDecision::Publish))
        .err()
        .unwrap();
    assert!(
        matches!(&err, SessionError::ResidentHandoff { slot, .. } if slot == "x"),
        "{err}"
    );
    assert!(b.plan.stream().ensure_idle().is_err());
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert_eq!(head.version().unwrap(), *base.version());
    check_values(&head.pin().unwrap(), &[1., 91., -1., 92.], 2.);

    let (_c, c) = fixture("commit-retry", "growth-target", &group, &spec, 4);
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let (published, saved) = grow(&c, ticket)
        .publish_with_checkpoint(&host, 36, |_| {
            assert!(receipt.outcome().is_none());
            assert_eq!(head.version().unwrap(), *base.version());
            Ok(StateDecision::Publish)
        })
        .unwrap()
        .unwrap();
    assert_eq!(c.bytes(), 36 + 36);
    assert_eq!(
        c.last_destination(),
        saved
            .get()
            .get("x")
            .unwrap()
            .try_as_host_bytes()
            .unwrap()
            .as_ptr() as usize
    );
    assert_eq!(published.state.version(), saved.version());
    assert_eq!(saved.version().epoch(), 1);
    assert_eq!(
        receipt.outcome(),
        Some(&WriteOutcome::Published(saved.version().clone()))
    );
    drop(published);
    drop(c);
    let (_d, d) = fixture("commit-reload", "growth-target", &group, &spec, 4);
    d.plan
        .stage_repair(&head, &saved, LIMITS)
        .unwrap()
        .install(&head)
        .unwrap();
    assert_eq!(head.version().unwrap(), *saved.version());
    check_values(
        &head.pin().unwrap(),
        &[3., 13., 14., 15., 1., 23., 24., 25.],
        4.,
    );
    let next = d
        .plan
        .warmup(reserve(&head), &[], &mut d.outputs(), 65536)
        .unwrap()
        .publish()
        .unwrap()
        .state;
    assert_eq!(next.version().epoch(), 2);
    check_values(&next, &[7., 17., 18., 19., 5., 27., 28., 29.], 8.);
}

#[test]
fn lost_device_continues_on_cpu_then_returns_without_replay_or_a_second_writer() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("fallback-source", "growth-late-failure", &group, &spec, 2);
    let source = start(&a.plan, &spec);
    let alias = source.clone();
    let host = HostTensorAllocator::standalone();
    let step = |f: &Fixture, head| f.plan.warmup(reserve(head), &[], &mut f.outputs(), 65536);
    let (first, checkpoint) = step(&a, &source)
        .unwrap()
        .publish_with_checkpoint(&host, 20, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert!(step(&a, &source).is_err());
    assert!(a.plan.stream().ensure_idle().is_err());
    let bytes = a.bytes();
    let mut cpu = host_profile(&group, &spec, 2);
    let pending = reserve(&source);
    assert!(matches!(
        cpu.take_over_checkpoint(&source, &checkpoint),
        Err(SessionError::StateConflict(StateConflict::Busy))
    ));
    drop(pending);
    assert!(matches!(
        cpu.take_over_checkpoint(&first.state.fork(), &checkpoint),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    for wrong in [
        host_profile(&group, &schema_for(&group), 2),
        host_profile(&group, &spec, 4),
    ] {
        assert!(wrong.take_over_checkpoint(&source, &checkpoint).is_err());
        assert_eq!(alias.version().unwrap(), *checkpoint.version());
    }
    let recovered = cpu.take_over_checkpoint(&source, &checkpoint).unwrap();
    assert_eq!(recovered.version().unwrap(), *first.state.version());
    assert_eq!(alias.version(), Err(StateConflict::Revoked));
    assert_eq!(a.bytes(), bytes);
    let fork = recovered.pin().unwrap().fork();
    let second = cpu
        .run(recovered.reserve(checkpoint.version()).unwrap(), &[])
        .unwrap()
        .state;
    assert_eq!(second.version().epoch(), 2);
    assert_eq!(
        second.get().get("x").unwrap().to_vec_f32(),
        [7., 97., 5., 98.]
    );
    assert_eq!(
        fork.pin().unwrap().get().get("v").unwrap().to_vec_f32(),
        [4.]
    );

    let (_b, b) = fixture("fallback-broken", "growth-upload-failure", &group, &spec, 2);
    assert!(b.plan.take_over_host(&recovered, &second, LIMITS).is_err());
    assert!(b.plan.stream().ensure_idle().is_err());
    assert_eq!(recovered.version().unwrap(), *second.version());
    let (_c, c) = fixture("fallback-return", "growth-target", &group, &spec, 2);
    let write = recovered.reserve(second.version()).unwrap();
    assert!(matches!(
        c.plan.take_over_host(&recovered, &second, LIMITS),
        Err(SessionError::StateConflict(StateConflict::Busy))
    ));
    drop(write);
    assert!(
        c.plan
            .take_over_host(&recovered, &second, ResidentTransferLimits::default())
            .is_err()
    );
    assert_eq!(c.bytes(), 0);
    let returned = c.plan.take_over_host(&recovered, &second, LIMITS).unwrap();
    assert_eq!(c.bytes(), 20);
    assert_eq!(
        c.last_source(),
        second.get().get("x").unwrap().as_bytes().as_ptr() as usize
    );
    assert_eq!(returned.version().unwrap(), *second.version());
    assert_eq!(recovered.version(), Err(StateConflict::Revoked));
    assert_eq!(second.get().get("v").unwrap().to_vec_f32(), [8.]);
    assert!(matches!(
        cpu.take_over_checkpoint(&returned, &checkpoint),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    let third = step(&c, &returned).unwrap().publish().unwrap().state;
    assert_eq!(third.version().epoch(), 3);
    check_values(&third, &[15., 105., 13., 106.], 16.);
}

#[test]
fn original_host_pin_recovers_the_first_failed_device_step_without_readback() {
    let (group, spec) = profiles();
    let mut cpu = host_profile(&group, &spec, 2);
    let head = StateHandle::new(initial_bundle(&spec));
    let original = head.pin().unwrap();
    let saved = cpu
        .run(head.reserve(original.version()).unwrap(), &[])
        .unwrap()
        .state;
    let (_dir, device) = fixture("first-fence", "growth-fence-failure", &group, &spec, 2);
    let active = device.plan.take_over_host(&head, &saved, LIMITS).unwrap();
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    assert_eq!(device.bytes(), 20);
    let ticket = reserve(&active);
    let receipt = ticket.receipt();
    let error = device
        .plan
        .warmup(ticket, &[], &mut device.outputs(), 65536)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("fixture replay fence failed"),
        "{error}"
    );
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    assert!(device.plan.stream().ensure_idle().is_err());
    let bytes = device.bytes();
    let (_other, replacement) = fixture("first-repair", "growth-target", &group, &spec, 2);
    assert!(matches!(
        replacement.plan.stage_repair(&active, &original, LIMITS),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert_eq!(replacement.bytes(), 0);
    replacement
        .plan
        .stage_repair(&active, &saved, LIMITS)
        .unwrap()
        .install(&active)
        .unwrap();
    assert_eq!(replacement.bytes(), 20);
    assert_eq!(device.bytes(), bytes);
    assert_eq!(active.version().unwrap(), *saved.version());
    // The same Host pin can resume the writer after repair, without
    // reading either device or duplicating even one tensor.
    let recovered = cpu.take_over_checkpoint(&active, &saved).unwrap();
    assert!(std::ptr::eq(recovered.pin().unwrap().get(), saved.get()));
    assert_eq!(replacement.bytes(), 20);
    let step = cpu
        .run(recovered.reserve(saved.version()).unwrap(), &[])
        .unwrap();
    assert_eq!(step.state.version().epoch(), 2);
    assert_eq!(
        step.state.get().get("x").unwrap().to_vec_f32(),
        [7., 97., 5., 98.]
    );
}

#[test]
fn host_and_device_can_promote_each_others_children_at_the_exact_fork_point() {
    let (group, spec) = profiles();
    let mut cpu = host_profile(&group, &spec, 2);
    let (_dir, device) = fixture("promotion", "growth-target", &group, &spec, 2);
    let host = HostTensorAllocator::standalone();
    let parent = start(&device.plan, &spec);
    let base = parent.pin().unwrap();
    let snapshot = base.host_checkpoint(&host, 20).unwrap();
    let (child, point) = snapshot.fork_for_promotion();
    let next = cpu
        .run(child.reserve(&child.version().unwrap()).unwrap(), &[])
        .unwrap()
        .state;
    assert_eq!(parent.version().unwrap(), *base.version());
    let bytes = device.bytes();
    assert!(
        device
            .plan
            .upload_checkpoint(&next, ResidentTransferLimits::default())
            .is_err()
    );
    assert_eq!(device.bytes(), bytes);
    let candidate = device.plan.upload_checkpoint(&next, LIMITS).unwrap();
    assert_eq!(candidate.version(), next.version());
    assert_eq!(child.version().unwrap(), *next.version());
    let selected = parent
        .reserve(point.parent())
        .unwrap()
        .promote(&point, &candidate)
        .unwrap();
    assert_eq!(selected.version().epoch(), 1);
    assert!(matches!(
        parent.reserve(point.parent()),
        Err(StateConflict::Stale { .. })
    ));
    check_values(&base, &[1., 91., -1., 92.], 2.);
    check_values(&selected, &[3., 93., 1., 94.], 4.);

    // Reverse the route. A checkpoint taken before Device publication
    // carries the child's committed version back to its Host parent.
    let (branch, fork) = candidate.fork_for_promotion();
    let (step, saved) = device
        .plan
        .warmup(reserve(&branch), &[], &mut device.outputs(), 65536)
        .unwrap()
        .publish_with_checkpoint(&host, 20, |_| Ok(StateDecision::Publish))
        .unwrap()
        .unwrap();
    assert_eq!(step.state.version(), saved.version());
    assert!(matches!(
        child
            .reserve(fork.parent())
            .unwrap()
            .promote(&fork, &snapshot),
        Err(StateConflict::WrongBranch)
    ));
    let promoted = child
        .reserve(fork.parent())
        .unwrap()
        .promote(&fork, &saved)
        .unwrap();
    assert!(std::ptr::eq(promoted.get(), saved.get()));
    assert_eq!(promoted.version().epoch(), 2);
    assert_eq!(promoted.get().get("v").unwrap().to_vec_f32(), [8.]);
    assert_eq!(next.get().get("v").unwrap().to_vec_f32(), [4.]);
    assert_eq!(parent.version().unwrap(), *selected.version());
}

#[test]
fn takeover_rejects_a_shared_symbol_conflict_before_retiring_device_access() {
    let (group, spec) = profiles();
    let (_dir, f) = fixture("fallback-symbol", "growth-source", &group, &spec, 2);
    let source = start(&f.plan, &spec);
    let checkpoint = source
        .pin()
        .unwrap()
        .host_checkpoint(&HostTensorAllocator::standalone(), 20)
        .unwrap();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let shared = graph.intern_symbol("shared");
    for (name, shape) in [
        ("x", vec![2.into(), shared.into()]),
        ("v", vec![shared.into()]),
    ] {
        let input = graph.create_named_value(name, DataType::Float32, shape.clone());
        let output = graph.create_named_value(format!("{name}1"), DataType::Float32, shape);
        graph.add_input(input);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(input)],
            vec![output],
        ));
        graph.add_output(output);
    }
    let mut target = bind_host(&group, &spec, graph);
    let error = target
        .take_over_checkpoint(&source, &checkpoint)
        .err()
        .unwrap();
    assert!(error.to_string().contains("extent"), "{error}");
    let seed = initializer();
    let error = target
        .plan_from_resident(reserve(&source), Some(&checkpoint), &[change(&seed)])
        .err()
        .unwrap();
    assert!(error.to_string().contains("extent"), "{error}");
    assert_eq!(source.version().unwrap(), *checkpoint.version());
    check_values(&source.pin().unwrap(), &[1., 91., -1., 92.], 2.);
}
