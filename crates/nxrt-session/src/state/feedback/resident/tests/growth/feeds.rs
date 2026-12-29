//! Two feeds flank the state port. Complete both before opening a writer.
use super::*;
use nxrt_ep_api::HostOutputBytes;
use std::sync::atomic::{AtomicUsize, Ordering};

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
    let x = || ResidentFeed::Device(a.plan.stream(), frame.get().get("x").unwrap());
    let d = || ResidentFeed::Device(b.plan.stream(), delta.get().get("v").unwrap());
    let bytes = || (a.bytes(), b.bytes(), c.bytes(), c.live_allocations());
    let before = bytes();
    let plan = || c.plan.plan_inputs([x(), d()]).unwrap();
    assert!(c.plan.plan_inputs([x()]).is_err());
    let err = c.plan.plan_inputs([x(), x()]).err().unwrap();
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
        .plan_inputs([
            ResidentFeed::Device(c.plan.stream(), &local),
            ResidentFeed::Device(c.plan.stream(), &all_local),
        ])
        .unwrap();
    assert_eq!(shared.cost().shared_bytes, 20);
    let values = shared.stage(Default::default()).unwrap();
    assert_eq!((c.bytes(), c.live_allocations()), before);
    drop((values, all_local));
    let plan = c
        .plan
        .plan_inputs([
            ResidentFeed::Device(c.plan.stream(), &local),
            ResidentFeed::Device(a.plan.stream(), pin.get().get("v").unwrap()),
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
            .plan_inputs([
                ResidentFeed::Device(a.plan.stream(), pin.get().get("x").unwrap()),
                ResidentFeed::Device(a.plan.stream(), pin.get().get("v").unwrap()),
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
    let x = || ResidentFeed::Device(a.plan.stream(), pin.get().get("x").unwrap());
    let d = || ResidentFeed::Device(b.plan.stream(), replica.get().get("v").unwrap());
    // The replica fails copy four after two uploads and a diagnostic read.
    b.plan
        .stream()
        .readback(replica.get().get("v").unwrap())
        .unwrap();
    let plan = || c.plan.plan_inputs([x(), d()]).unwrap();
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

    let original = ResidentFeed::Device(a.plan.stream(), pin.get().get("v").unwrap());
    let feeds = c
        .plan
        .plan_inputs([x(), original])
        .unwrap()
        .stage(COPY)
        .unwrap();
    assert_eq!(
        c.plan.stream().readback(&feeds[1]).unwrap(),
        2f32.to_ne_bytes()
    );
}

// A completed stereo audio block. The pool recycles the entire frame,
// including the four-byte header, when the last reader retires.
#[repr(C, align(4))]
struct Frame([u8; 20], Arc<AtomicUsize>);

impl Frame {
    fn ready(recycled: &Arc<AtomicUsize>) -> Self {
        let mut data = [0xff; 20];
        for (chunk, sample) in data[4..].chunks_exact_mut(4).zip([1f32, 2., 3., 4.]) {
            chunk.copy_from_slice(&sample.to_ne_bytes());
        }
        Self(data, recycled.clone())
    }
}

impl AsRef<[u8]> for Frame {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        self.0.fill(0);
        self.1.fetch_add(1, Ordering::SeqCst);
    }
}

fn samples(bytes: HostOutputBytes) -> ResidentFeed<'static> {
    ResidentFeed::Host {
        dtype: DataType::Float32,
        shape: &[2, 2],
        bytes,
    }
}

#[test]
fn retained_frame_recycles_after_last_upload_and_drives_feedback() {
    let (_dir, c, spec) = consumer("audio-block", "growth-target");
    let recycled = Arc::new(AtomicUsize::new(0));
    let bytes = HostOutputBytes::retain_slice(Frame::ready(&recycled), 4..20).unwrap();
    let address = bytes.as_ptr() as usize;
    let delta = c.plan.upload_input(2, &2f32.to_ne_bytes()).unwrap();
    let limits = ResidentTransferLimits {
        host_staging: 0,
        device_inputs: 16,
    };
    let before = (c.bytes(), c.live_allocations());
    let refused = c
        .plan
        .plan_inputs([
            samples(bytes.clone()),
            ResidentFeed::Device(c.plan.stream(), &delta),
        ])
        .unwrap();
    assert!(
        refused
            .stage(ResidentTransferLimits {
                device_inputs: 15,
                ..limits
            })
            .is_err()
    );
    assert_eq!((c.bytes(), c.live_allocations()), before);
    let paused = c
        .plan
        .plan_input(0, samples(bytes.clone()))
        .unwrap()
        .stage(limits)
        .unwrap();
    let planned = c
        .plan
        .plan_inputs([
            samples(bytes),
            ResidentFeed::Device(c.plan.stream(), &delta),
        ])
        .unwrap();
    assert_eq!(
        planned.cost(),
        ResidentTransitionCost {
            shared_bytes: 4,
            upload_bytes: 16,
            ..Default::default()
        }
    );
    assert_eq!(recycled.load(Ordering::SeqCst), 0);
    let feeds = planned.stage(limits).unwrap();
    assert_eq!(c.last_source(), address);
    assert_eq!(recycled.load(Ordering::SeqCst), 0);
    drop(paused);
    assert_eq!(recycled.load(Ordering::SeqCst), 1);

    // The original Host bytes have already been overwritten. The Device
    // consumer sees the exact subrange through the completed upload.
    let initial = spec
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
        [4f32, 5., 6., 7.].map(f32::to_ne_bytes).concat()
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
fn retained_frame_rejects_invalid_views_before_device_work() {
    let (_dir, c, _) = consumer("bad-frame", "growth-target");
    let recycled = Arc::new(AtomicUsize::new(0));
    let before = (c.bytes(), c.live_allocations());
    let range = |r| HostOutputBytes::retain_slice(Frame::ready(&recycled), r);
    assert!(range(4..21).unwrap_err().to_string().contains("20-byte"));
    for (dtype, shape, span, reason) in [
        (DataType::Int32, [2, 2], 4..20, "Int32"),
        (DataType::Float32, [1, 4], 4..20, "[1, 4]"),
        (DataType::Float32, [2, 2], 1..17, "alignment"),
        (DataType::Float32, [2, 2], 4..19, "16 native-endian bytes"),
    ] {
        let feed = ResidentFeed::Host {
            dtype,
            shape: &shape,
            bytes: range(span).unwrap(),
        };
        let error = c.plan.plan_input(0, feed).err().unwrap();
        assert!(error.to_string().contains(reason), "{error}");
    }
    let plan = c
        .plan
        .plan_input(0, samples(range(4..20).unwrap()))
        .unwrap();
    assert!(plan.stage(Default::default()).is_err());
    assert_eq!(recycled.load(Ordering::SeqCst), 6);
    assert_eq!((c.bytes(), c.live_allocations()), before);
}

#[test]
fn lost_upload_quarantines_only_the_unfenced_frame() {
    let (_dir, c, _) = consumer("lost-frame", "growth-upload-failure");
    let completed = Arc::new(AtomicUsize::new(0));
    let lost = Arc::new(AtomicUsize::new(0));
    let frame = HostOutputBytes::retain_slice(Frame::ready(&completed), 4..20).unwrap();
    let delta = HostOutputBytes::retain_slice(Frame::ready(&lost), 4..8).unwrap();
    let address = delta.as_ptr() as usize;
    let plan = c
        .plan
        .plan_inputs([
            samples(frame),
            ResidentFeed::Host {
                dtype: DataType::Float32,
                shape: &[1],
                bytes: delta,
            },
        ])
        .unwrap();
    let error = plan
        .stage(ResidentTransferLimits {
            host_staging: 0,
            device_inputs: 20,
        })
        .err()
        .unwrap();
    assert!(
        matches!(error, SessionError::ResidentFeed { input: 2, .. }),
        "{error}"
    );
    assert_eq!(c.last_source(), address);
    assert!(c.plan.stream().is_quarantined().unwrap());
    drop(c);
    assert_eq!(completed.load(Ordering::SeqCst), 1);
    assert_eq!(lost.load(Ordering::SeqCst), 0);
}
