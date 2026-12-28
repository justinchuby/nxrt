//! Two feeds flank the state port. Complete both before opening a writer.
use super::*;

const COPY: ResidentTransferLimits = ResidentTransferLimits {
    host_staging: 16,
    device_inputs: 20,
};

fn consumer(label: &str, name: &str) -> (impl Drop, Fixture, TensorStateSpec) {
    let (dir, image, plugin) = growth_plugin(label, name);
    let group = SharedWeightGroup::new("consumer");
    let spec = TensorStateSpec::new(&group, vec![profile_slots().remove(0)]).unwrap();
    let provider = Arc::new(PluginExecutionProvider::new(plugin, test_cpu()).unwrap());
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, x1] =
        ["x", "x1"].map(|n| g.create_named_value(n, DataType::Float32, static_shape([2, 2])));
    let [v, delta, v1] =
        ["v", "delta", "v1"].map(|n| g.create_named_value(n, DataType::Float32, static_shape([1])));
    g.set_inputs(vec![x, v, delta]);
    g.set_outputs(vec![x1, v1]);
    for (a, b, out) in [(x, v, x1), (v, delta, v1)] {
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(b)],
            vec![out],
        ));
    }
    let session = InferenceSession::builder()
        .model_graph(g, Default::default())
        .execution_provider(provider.clone())
        .weight_sharing_group(&group)
        .build()
        .unwrap();
    let plan = session
        .resident_program()
        .unwrap()
        .require_owner(&provider)
        .unwrap()
        .prepare_feedback(
            &spec,
            &[GraphStateBinding {
                slot: "v",
                input: "v",
                output: "v1",
            }],
        )
        .unwrap();
    (dir, Fixture { plan, image }, spec)
}

#[test]
fn reserve_all_feeds_before_reading_and_reuse_the_largest_bridge() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("frames", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("increments", "growth-source", &group, &spec, 2);
    let (_c, c, dest_spec) = consumer("consume", "growth-allocation-failure");
    let frame = start(&a.plan, &spec).pin().unwrap();
    let delta = start(&b.plan, &spec).pin().unwrap();
    let x = (a.plan.stream(), frame.get().get("x").unwrap());
    let d = (b.plan.stream(), delta.get().get("v").unwrap());
    let bytes = || (a.bytes(), b.bytes(), c.bytes(), c.live_allocations());
    let before = bytes();
    let plan = || c.plan.plan_inputs(&[x, d]).unwrap();
    assert!(c.plan.plan_inputs(&[x]).is_err());
    let err = c.plan.plan_inputs(&[x, x]).err().unwrap();
    assert!(err.to_string().contains("graph input 2"), "{err}");
    assert_eq!(
        plan().cost(),
        ResidentTransitionCost {
            shared_bytes: 0,
            readback_bytes: 20,
            upload_bytes: 20,
            peak_staging_bytes: 16,
        }
    );
    for limits in [
        ResidentTransferLimits {
            host_staging: 15,
            ..COPY
        },
        ResidentTransferLimits {
            device_inputs: 19,
            ..COPY
        },
    ] {
        let error = plan().stage(limits).err().unwrap();
        assert!(
            error
                .to_string()
                .contains("16 Host staging bytes and 20 new Device input bytes"),
            "{error}"
        );
    }
    // The fixture refuses the second Device allocation once.
    let error = plan().stage(COPY).err().unwrap();
    assert!(
        matches!(error, SessionError::ResidentFeed { input: 2, .. }),
        "{error}"
    );
    assert_eq!(bytes(), before);
    let feeds = plan().stage(COPY).unwrap();
    assert_eq!(bytes(), (before.0 + 16, before.1 + 4, 20, 2));
    assert_ne!(a.last_destination(), 0);
    assert_eq!(a.last_destination(), b.last_destination());
    assert_eq!(c.last_source(), b.last_destination());

    let initial = dest_spec
        .initial(vec![("v", Tensor::from_f32(&[1], &[3.]).unwrap())])
        .unwrap();
    let head = c.plan.start(initial).unwrap();
    let mut outputs = [16, 4]
        .map(|n| c.plan.stream().allocate(n).unwrap())
        .into_iter()
        .collect();
    let step = c
        .plan
        .warmup(reserve(&head), &[&feeds[0], &feeds[1]], &mut outputs, 65536)
        .unwrap()
        .publish()
        .unwrap();
    assert_eq!(
        c.plan.stream().readback(&step.outputs[0]).unwrap(),
        [4f32, 94., 2., 95.].map(f32::to_ne_bytes).concat()
    );
    assert_eq!(
        c.plan
            .stream()
            .readback(step.state.get().get("v").unwrap())
            .unwrap(),
        5f32.to_ne_bytes()
    );
}

#[test]
fn mixed_feeds_pin_local_storage_and_only_charge_remote_bytes() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("external", "growth-source", &group, &spec, 2);
    let (_c, c, _) = consumer("mixed", "growth-target");
    let pin = start(&a.plan, &spec).pin().unwrap();
    let local = c.plan.upload_input(0, &[0; 16]).unwrap();
    let all_local = c.plan.upload_input(2, &2f32.to_ne_bytes()).unwrap();
    let before = (c.bytes(), c.live_allocations());
    let shared = c
        .plan
        .plan_inputs(&[(c.plan.stream(), &local), (c.plan.stream(), &all_local)])
        .unwrap();
    assert_eq!(shared.cost().shared_bytes, 20);
    let values = shared.stage(Default::default()).unwrap();
    assert_eq!((c.bytes(), c.live_allocations()), before);
    drop((values, all_local));
    let plan = c
        .plan
        .plan_inputs(&[
            (c.plan.stream(), &local),
            (a.plan.stream(), pin.get().get("v").unwrap()),
        ])
        .unwrap();
    assert_eq!(
        plan.cost(),
        ResidentTransitionCost {
            shared_bytes: 16,
            readback_bytes: 4,
            upload_bytes: 4,
            peak_staging_bytes: 4,
        }
    );
    let before = c.bytes();
    let feeds = plan
        .stage(ResidentTransferLimits {
            host_staging: 4,
            device_inputs: 4,
        })
        .unwrap();
    assert_eq!((c.bytes() - before, c.live_allocations()), (4, 2));
    let local = local.try_into_allocation().err().unwrap();
    drop(feeds);
    assert!(local.try_into_allocation().is_ok());
}

#[test]
fn second_feed_failure_quarantines_only_the_failed_runtime() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("source", "growth-source", &group, &spec, 2);
    let (_c, c, _) = consumer("lost-feed", "growth-upload-failure");
    let head = start(&a.plan, &spec);
    let pin = head.pin().unwrap();
    let plan = || {
        c.plan
            .plan_inputs(&[
                (a.plan.stream(), pin.get().get("x").unwrap()),
                (a.plan.stream(), pin.get().get("v").unwrap()),
            ])
            .unwrap()
    };
    let retry = plan();
    let error = plan().stage(COPY).err().unwrap();
    assert!(
        error.to_string().contains("fixture lost completion"),
        "{error}"
    );
    assert!(matches!(error, SessionError::ResidentFeed { input: 2, .. }));
    assert!(c.plan.stream().is_quarantined().unwrap());
    let before = (a.bytes(), c.bytes());
    assert!(retry.stage(COPY).is_err());
    assert_eq!((a.bytes(), c.bytes()), before);
    assert_eq!(head.version().unwrap(), *pin.version());
    check_values(&pin, &[1., 91., -1., 92.], 2.);
}

#[test]
fn failed_second_read_releases_earlier_inputs_and_allows_healthy_retry() {
    let (group, spec) = profiles();
    let (_a, a) = fixture("original", "growth-source", &group, &spec, 2);
    let (_b, b) = fixture("lost-replica", "growth-read-failure", &group, &spec, 2);
    let (_c, c, _) = consumer("retry", "growth-target");
    let pin = start(&a.plan, &spec).pin().unwrap();
    let replica = b.plan.plan_handoff(&pin).unwrap().replicate(COPY).unwrap();
    let x = (a.plan.stream(), pin.get().get("x").unwrap());
    let d = (b.plan.stream(), replica.get().get("v").unwrap());
    // The replica fails copy four after two uploads and a diagnostic read.
    d.0.readback(d.1).unwrap();
    let plan = || c.plan.plan_inputs(&[x, d]).unwrap();
    let pending = plan();
    let error = plan().stage(COPY).err().unwrap();
    assert!(
        matches!(error, SessionError::ResidentFeed { input: 2, .. }),
        "{error}"
    );
    assert!(b.plan.stream().is_quarantined().unwrap());
    assert_eq!((c.bytes(), c.live_allocations()), (16, 0));
    let before = (a.bytes(), b.bytes(), c.bytes());
    assert!(pending.stage(COPY).is_err());
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), before);

    let original = (a.plan.stream(), pin.get().get("v").unwrap());
    let feeds = c
        .plan
        .plan_inputs(&[x, original])
        .unwrap()
        .stage(COPY)
        .unwrap();
    assert_eq!(
        c.plan.stream().readback(&feeds[1]).unwrap(),
        2f32.to_ne_bytes()
    );
}
