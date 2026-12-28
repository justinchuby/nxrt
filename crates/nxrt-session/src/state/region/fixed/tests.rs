use super::*;
mod host;
mod transition;
use nxrt_ep_api::{
    Result as EpResult,
    state_region::{CompletedFeedback, FeedbackOutputs},
};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    DataType::Float32,
    Graph, Node, NodeId,
    state::{self, FixedBundleFeedback},
    static_shape,
};

const LIMIT: FeedbackCapacity = FeedbackCapacity {
    banks: 2,
    lanes: 1,
    max_buffer_bytes: 32,
};
const STORAGE: FeedbackStorage = FeedbackStorage {
    banks: 2,
    lanes: 1,
    state_bytes: 16,
    bank_bytes: 32,
    staging_bytes: 0,
};

fn source() -> NativeStateGraph {
    graph(&["prior"])
}

fn graph(names: &[&str]) -> NativeStateGraph {
    let mut g = Graph::new();
    g.ir_version = Some(14);
    g.set_opset_import("", 29);
    g.set_opset_import(state::DOMAIN, state::VERSION);
    for &name in names {
        let [prior, next] = [name.to_string(), format!("{name}_next")].map(|name| {
            let id = g.create_named_value(name, Float32, vec![]);
            g.value_mut(id)
                .set_declared_type(Some(state::bundle_type()));
            id
        });
        let shape = static_shape([4]);
        let x = g.create_value(Float32, shape.clone());
        let y = g.create_value(Float32, shape.clone());
        let spec = state::BundleSpec {
            schema: "counter.v1".into(),
            fields: vec![state::BundleField {
                name: "x".into(),
                dtype: Float32,
                shape,
            }],
        };
        g.add_input(prior);
        g.add_output(next);
        g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
        for n in [
            Node::new(NodeId(0), "StateRead", vec![Some(prior)], vec![x]),
            Node::new(
                NodeId(0),
                "StateReplace",
                vec![Some(prior), Some(y)],
                vec![next],
            ),
        ] {
            let mut n = n.with_domain(state::DOMAIN);
            n.attributes.extend(spec.attributes());
            g.insert_node(n);
        }
    }
    NativeStateGraph::new(g, &[]).unwrap()
}

enum Offer {
    Decline,
    Fail,
    Bind(FeedbackStorage),
    Copy(FeedbackStorage),
    Unreachable,
}

impl FixedBundleCompiler for Offer {
    fn supports_exact_transfer(&self) -> bool {
        matches!(self, Self::Copy(_))
    }
    fn probe(&self, graph: &FixedBundleFeedback, capacity: FeedbackCapacity) -> StateSupport {
        if matches!(self, Self::Copy(_)) {
            assert!(!graph.links.is_empty());
            return StateSupport::Whole;
        }
        assert_eq!(graph.links, [(0, 0)]);
        assert_eq!(capacity.max_buffer_bytes, LIMIT.max_buffer_bytes);
        match self {
            Self::Decline => StateSupport::Decline("no resident storage"),
            Self::Unreachable => panic!("continued probing after acceptance"),
            _ => StateSupport::Whole,
        }
    }
    fn compile(
        &self,
        _: &FixedBundleFeedback,
        _: FeedbackCapacity,
    ) -> EpResult<Box<dyn FixedBundleKernel>> {
        match self {
            Self::Bind(s) | Self::Copy(s) => Ok(Box::new(Driver::new(*s, None))),
            Self::Fail => Err(EpError::KernelFailed("compiler fault".into())),
            _ => panic!("compiled an unaccepted offer"),
        }
    }
}

type Completion = Box<dyn FnOnce() -> EpResult<CompletedFeedback>>;

struct Driver {
    storage: FeedbackStorage,
    next_result: Option<Box<dyn FeedbackSnapshot>>,
    on_seed: Option<Box<dyn FnOnce() -> EpResult<()>>>,
    reports: std::vec::IntoIter<FeedbackAvailability>,
    on_link: Option<Box<dyn FnOnce() -> EpResult<()>>>,
    completion: Option<Completion>,
}
impl Driver {
    fn new(storage: FeedbackStorage, on_seed: Option<Box<dyn FnOnce() -> EpResult<()>>>) -> Self {
        Self {
            storage,
            next_result: None,
            on_seed,
            reports: Default::default(),
            on_link: None,
            completion: None,
        }
    }

    fn submitted(&mut self, base: &dyn FeedbackSnapshot) -> Box<dyn FeedbackSubmission> {
        Box::new(transition::Submitted(
            self.successor(base),
            self.completion.take(),
        ))
    }

    fn successor(&mut self, base: &dyn FeedbackSnapshot) -> Box<dyn FeedbackSnapshot> {
        self.next_result.take().unwrap_or_else(|| {
            self.share_snapshot(base, &FeedbackFieldOrder::default())
                .expect("driver input")
        })
    }
}
struct Repeat(FeedbackStorage);
impl FixedBundleFactory for Repeat {
    fn bind(self: Arc<Self>, _: FeedbackCapacity) -> EpResult<Box<dyn FixedBundleKernel>> {
        // Deliberately return the old sizes even for a changed capacity.
        Ok(Box::new(Driver::new(self.0, None)))
    }
}
#[derive(Clone)]
struct Snapshot(Arc<[Vec<u8>]>);
impl FeedbackSnapshot for Snapshot {
    fn read(&self, out: &mut [TensorMut]) -> EpResult<()> {
        if self.0.is_empty() {
            return Err(EpError::KernelFailed("read fault".into()));
        }
        assert_eq!(out.len(), self.0.len());
        for (tensor, bytes) in out.iter_mut().zip(self.0.iter()) {
            nxrt_ep_api::tensor::host::write_dense_bytes(tensor, bytes)?;
        }
        Ok(())
    }
}
struct TestOutputs(Option<Snapshot>);
impl FeedbackOutputs for TestOutputs {
    fn read(self: Box<Self>, outputs: &mut [TensorMut]) -> EpResult<()> {
        match self.0 {
            Some(snapshot) => snapshot.read(outputs),
            None => {
                assert!(outputs.is_empty());
                Ok(())
            }
        }
    }
}
impl FixedBundleKernel for Driver {
    fn share_snapshot(
        &self,
        source: &dyn FeedbackSnapshot,
        order: &FeedbackFieldOrder,
    ) -> Option<Box<dyn FeedbackSnapshot>> {
        // This provider needs a Host bridge for any change in order.
        if order.indices().is_some() {
            return None;
        }
        let snapshot = (source as &dyn std::any::Any).downcast_ref::<Snapshot>()?;
        Some(Box::new(snapshot.clone()))
    }
    fn factory(&self) -> Option<Arc<dyn FixedBundleFactory>> {
        Some(Arc::new(Repeat(self.storage)))
    }
    fn storage(&self) -> FeedbackStorage {
        self.storage
    }
    fn availability(&mut self) -> Option<FeedbackAvailability> {
        self.reports.next()
    }
    fn seed(&mut self, fields: &[TensorView]) -> EpResult<Box<dyn FeedbackSnapshot>> {
        let bytes = fields
            .iter()
            .map(nxrt_ep_api::tensor::host::to_dense_bytes)
            .collect::<EpResult<Vec<_>>>()?;
        if let Some(hook) = self.on_seed.take() {
            hook()?;
        }
        Ok(Box::new(Snapshot(bytes.into())))
    }
    fn stage(
        &mut self,
        base: &dyn FeedbackSnapshot,
        _: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> EpResult<Box<dyn FeedbackSnapshot>> {
        assert!(!outputs.is_empty(), "unexpected forward reached the kernel");
        base.read(outputs)?;
        Ok(self.successor(base))
    }
    fn submit_resident(
        &mut self,
        base: &dyn FeedbackSnapshot,
        outputs: &dyn FeedbackOutputs,
        indices: &[usize],
    ) -> EpResult<Option<Box<dyn FeedbackSubmission>>> {
        let source = (outputs as &dyn std::any::Any)
            .downcast_ref::<TestOutputs>()
            .unwrap()
            .0
            .as_ref()
            .unwrap();
        let state = (base as &dyn std::any::Any)
            .downcast_ref::<Snapshot>()
            .unwrap();
        assert!(Arc::ptr_eq(&source.0, &state.0));
        if let Some(hook) = self.on_link.take() {
            hook()?;
        }
        if indices != [1, 0] {
            return Ok(None);
        }
        Ok(Some(self.submitted(base)))
    }
    fn submit(
        &mut self,
        base: &dyn FeedbackSnapshot,
        _: &[TensorView],
    ) -> EpResult<Box<dyn FeedbackSubmission>> {
        Ok(self.submitted(base))
    }
}

fn select(offers: &[Offer]) -> Result<StateSelection<FixedBundleProgram>> {
    let cpu = CpuExecutionProvider::new().unwrap();
    FixedBundleProgram::select_from(
        &source(),
        offers.iter().map(|o| {
            (
                &cpu as &dyn ExecutionProvider,
                Some(o as &dyn FixedBundleCompiler),
            )
        }),
        LIMIT,
        &[],
    )
}

#[test]
fn movable_drain_reports_late_failure_and_local_decline_preserves_finish() -> Result<()> {
    use std::{rc::Rc, sync::mpsc};
    struct Late(mpsc::Receiver<()>);
    impl FeedbackDrain for Late {
        fn wait_timeout(&self, _: Duration) -> bool {
            // This test polls only before releasing the fence.
            assert!(matches!(self.0.try_recv(), Err(mpsc::TryRecvError::Empty)));
            false
        }
        fn discard(self: Box<Self>) -> EpResult<()> {
            self.0.recv_timeout(Duration::from_secs(5)).unwrap();
            Err(EpError::KernelFailed("late device failure".into()))
        }
    }
    // The complete submission itself cannot move. A provider can separate
    // its thread-local result machinery from a portable retirement fence.
    struct Local(Rc<[u8; 16]>, Option<Late>);
    impl FeedbackDrain for Local {
        fn wait_timeout(&self, timeout: Duration) -> bool {
            self.1.as_ref().is_none_or(|f| f.wait_timeout(timeout))
        }
        fn discard(self: Box<Self>) -> EpResult<()> {
            self.1.map_or(Ok(()), |f| Box::new(f).discard())
        }
    }
    impl FeedbackSubmission for Local {
        fn try_into_drain(
            mut self: Box<Self>,
        ) -> std::result::Result<Box<dyn FeedbackDrain + Send>, Box<dyn FeedbackSubmission>>
        {
            match self.1.take() {
                Some(fence) => Ok(Box::new(fence)),
                None => Err(self),
            }
        }
        fn complete(self: Box<Self>) -> EpResult<CompletedFeedback> {
            assert!(self.1.is_none());
            Ok(CompletedFeedback {
                state: Box::new(Snapshot(Arc::from([self.0.to_vec()]))),
                outputs: Box::new(TestOutputs(None)),
            })
        }
    }
    let plan = select(&[Offer::Bind(STORAGE)])?.program.unwrap();
    let make = |fence| PendingFixedBundle {
        origin: plan.origin.clone(),
        pending: Box::new(Local(Rc::new([3; 16]), fence)),
    };
    let local = make(None).try_into_drain().err().unwrap();
    assert!(local.wait_timeout(Duration::ZERO));
    let mut out = [0; 4];
    local.finish(&mut [])?.read(&mut [output(&mut out)])?;
    assert_eq!(out, [0x03030303; 4]);
    let (signal, fence) = mpsc::channel();
    let drain = make(Some(Late(fence))).try_into_drain().ok().unwrap();
    let provider = plan.provider().to_owned();
    drop(plan);
    assert!(!drain.wait_timeout(Duration::ZERO));
    let worker = std::thread::spawn(move || drain.wait());
    signal.send(()).unwrap();
    let err = worker.join().unwrap().unwrap_err();
    assert!(
        matches!(&err, SessionError::StateProvider { provider: name, phase: "discard", .. } if *name == provider)
    );
    assert!(err.to_string().contains("late device failure"), "{err}");
    Ok(())
}

#[test]
fn declines_allow_fallback_and_compile_failure_is_terminal() {
    let native = source();
    let cpu = CpuExecutionProvider::new().unwrap();
    let none = FixedBundleProgram::select(&native, &[&cpu], LIMIT, &[]).unwrap();
    assert!(none.program.is_none());
    assert!(none.declines[0].reason.contains("no fixed bundle"));
    assert_eq!(native.lower_fixed_feedback().unwrap().links, [(0, 0)]);
    let e = select(&[Offer::Decline, Offer::Fail, Offer::Unreachable])
        .err()
        .unwrap();
    assert!(matches!(
        e,
        SessionError::StateProvider {
            phase: "compile",
            ..
        }
    ));
    assert!(e.to_string().contains("compiler fault"));
}

#[test]
fn availability_distinguishes_unknown_from_busy_and_checks_every_report() -> Result<()> {
    let mut plan = select(&[Offer::Bind(STORAGE)])?.program.unwrap();
    assert_eq!(plan.availability()?, None);
    let slots = |free_banks, free_lanes| FeedbackAvailability {
        free_banks,
        free_lanes,
    };
    plan.kernel = Box::new(Driver {
        reports: vec![
            slots(0, 1),
            slots(3, 1),
            slots(1, 0),
            slots(0, usize::MAX),
            slots(2, 1),
        ]
        .into_iter(),
        ..Driver::new(STORAGE, None)
    });
    for expected in [slots(0, 1), slots(1, 0)] {
        let free = plan.availability()?.unwrap();
        assert_eq!(free, expected);
        assert_eq!(free.can_seed(), expected.free_banks > 0);
        assert!(!free.can_submit());
        let error = plan.availability().unwrap_err().to_string();
        assert!(
            error.contains(plan.provider()) && error.contains("lease counts"),
            "{error}"
        );
    }
    assert!(plan.availability()?.unwrap().can_submit());
    assert_eq!(plan.availability()?, None);
    Ok(())
}

#[test]
fn lying_or_overflowing_storage_is_rejected_before_dispatch() {
    for storage in [
        FeedbackStorage {
            banks: 3,
            ..STORAGE
        },
        FeedbackStorage {
            lanes: 2,
            ..STORAGE
        },
        FeedbackStorage {
            staging_bytes: 1,
            ..STORAGE
        },
        FeedbackStorage {
            staging_bytes: usize::MAX,
            ..STORAGE
        },
    ] {
        let e = select(&[Offer::Bind(storage), Offer::Unreachable])
            .err()
            .unwrap();
        assert!(e.to_string().contains("buffer limit"), "{e}");
    }
}

#[test]
fn local_program_must_report_the_graph_payload_even_without_transfer() {
    for state_bytes in [0, 15, 17, usize::MAX] {
        let err = select(&[
            Offer::Bind(FeedbackStorage {
                state_bytes,
                ..STORAGE
            }),
            Offer::Unreachable,
        ])
        .err()
        .expect("wrong logical state size");
        assert!(err.to_string().contains("expected 16"), "{err}");
    }
}

#[test]
fn same_provider_and_shape_never_authorize_foreign_versions() {
    let plan = || {
        let s = select(&[Offer::Decline, Offer::Bind(STORAGE), Offer::Unreachable]).unwrap();
        assert_eq!(s.declines[0].reason, "no resident storage");
        s.program.unwrap()
    };
    let base = plan().seed(&[]).unwrap();
    let mut another = plan();
    assert!(
        another
            .stage(&base, &[], &mut [])
            .err()
            .unwrap()
            .to_string()
            .contains("foreign")
    );
    assert!(
        another
            .submit(&base, &[])
            .err()
            .unwrap()
            .to_string()
            .contains("foreign")
    );
    assert!(
        base.read(&mut [])
            .unwrap_err()
            .to_string()
            .contains("read fault")
    );
}

use crate::{
    HostTensorAllocator,
    state::{BundleOwner, StateConflict, StateHandle, WriteCancellation, WriteOutcome},
};
use nxrt_ep_api::{DevicePtr, DevicePtrMut};

fn bound(names: &[&str], bindings: &[FixedBundleBinding<'_>]) -> Result<FixedBundleProgram> {
    bound_source(&graph(names), bindings)
}

fn bound_source(
    source: &NativeStateGraph,
    bindings: &[FixedBundleBinding<'_>],
) -> Result<FixedBundleProgram> {
    let ep = CpuExecutionProvider::new().unwrap();
    let states = source
        .graph()
        .inputs()
        .iter()
        .filter(|&&id| source.plan().schema().bundle_spec(id).is_some())
        .count();
    let storage = FeedbackStorage {
        state_bytes: 16 * states,
        bank_bytes: 32 * states,
        ..STORAGE
    };
    let offers = [Offer::Unreachable, Offer::Copy(storage)];
    let choice = FixedBundleProgram::select_from(
        source,
        offers.iter().map(|c| {
            (
                &ep as &dyn ExecutionProvider,
                Some(c as &dyn FixedBundleCompiler),
            )
        }),
        FeedbackCapacity {
            max_buffer_bytes: storage.bank_bytes,
            ..LIMIT
        },
        bindings,
    )?;
    assert!(choice.declines[0].reason.contains("lossless"));
    Ok(choice.program.unwrap())
}

fn view(data: &[u32; 4]) -> TensorView<'_> {
    TensorView::new(
        DevicePtr(data.as_ptr().cast()),
        Float32,
        &[4],
        &[1],
        DeviceId::cpu(),
    )
}
fn output(data: &mut [u32; 4]) -> TensorMut<'_> {
    TensorMut::new(
        DevicePtrMut(data.as_mut_ptr().cast()),
        Float32,
        &[4],
        &[1],
        DeviceId::cpu(),
    )
}

#[test]
fn prepared_code_rechecks_capacity_and_never_inherits_slot_authority() -> Result<()> {
    let host = HostTensorAllocator::new(Arc::new(CpuExecutionProvider::new().unwrap()))?;
    let owner = BundleOwner::new();
    let binding = FixedBundleBinding {
        input: "a",
        slot: "left",
        owner: &owner,
    };
    let mut original = bound(&["a"], &[binding])?;
    let prepared = original.prepared().unwrap();
    let mut invalid = original.prepared().unwrap();
    invalid.factory = Arc::new(Repeat(FeedbackStorage {
        state_bytes: 8,
        ..STORAGE
    }));
    let err = invalid.bind(LIMIT, &[]).err().unwrap();
    assert!(err.to_string().contains("expected 16"), "{err}");
    let head = StateHandle::new(original.seed(&[view(&[42; 4])])?);
    let old = head.pin()?;
    let cut = old.host_checkpoint(&host, 16)?;
    drop(original);

    for capacity in [
        FeedbackCapacity { lanes: 0, ..LIMIT },
        FeedbackCapacity {
            banks: 3,
            max_buffer_bytes: 48,
            ..LIMIT
        },
        FeedbackCapacity {
            max_buffer_bytes: 31,
            ..LIMIT
        },
    ] {
        assert!(prepared.bind(capacity, &[binding]).is_err());
    }
    assert!(
        prepared
            .bind(
                LIMIT,
                &[FixedBundleBinding {
                    input: "other",
                    ..binding
                }]
            )
            .is_err()
    );
    let upload = FixedBundleUpload::DeviceOnly { max_bytes: 16 };
    let other = BundleOwner::new();
    let mut isolated = prepared.bind(
        LIMIT,
        &[FixedBundleBinding {
            owner: &other,
            ..binding
        }],
    )?;
    assert!(isolated.replicate(&cut, upload).is_err());
    assert!(isolated.try_share(&old).is_err());
    let mut renamed = prepared.bind(
        LIMIT,
        &[FixedBundleBinding {
            slot: "right",
            ..binding
        }],
    )?;
    assert!(renamed.replicate(&cut, upload).is_err());
    assert!(renamed.try_share(&old).is_err());
    let mut local = prepared.bind(LIMIT, &[])?;
    assert!(local.replicate(&cut, upload).is_err());
    assert!(local.try_share(&old).is_err());
    assert!(local.prepared().unwrap().bind(LIMIT, &[binding]).is_err());
    let mut authorized = prepared.bind(LIMIT, &[binding])?;
    assert!(authorized.submit(old.get(), &[]).is_err());
    let restored = authorized.replicate(&cut, upload)?;
    let mut values = [0; 4];
    restored.get().read(&mut [output(&mut values)])?;
    assert_eq!(values, [42; 4]);
    assert_eq!(head.version()?, *cut.version());
    Ok(())
}

#[test]
fn shared_bank_pins_storage_and_standby_without_moving_the_writer() -> Result<()> {
    let host = HostTensorAllocator::standalone();
    let binding = FixedBundleBinding {
        input: "a",
        slot: "history",
        owner: &BundleOwner::new(),
    };
    let mut first = bound(&["a"], &[binding])?;
    let target = bound(
        &["b"],
        &[FixedBundleBinding {
            input: "b",
            ..binding
        }],
    )?;
    let seed = first
        .seed(&[view(&[11; 4])])?
        .with_host_standby(&host, 16)?;
    let head = StateHandle::new(seed);
    let pin = head.pin()?;
    assert!(std::ptr::eq(
        first.try_share(&pin)?.unwrap().get(),
        pin.get()
    ));
    drop(first);
    let ticket = head.reserve(pin.version())?;
    let replica = target.try_share(&pin)?.unwrap();
    fn bank(state: &FixedBundleVersion) -> &Arc<[Vec<u8>]> {
        &(state.value.as_ref() as &dyn std::any::Any)
            .downcast_ref::<Snapshot>()
            .unwrap()
            .0
    }
    assert!(Arc::ptr_eq(bank(pin.get()), bank(replica.get())));
    assert!(std::ptr::eq(
        pin.host_standby().unwrap().get(),
        replica.host_standby().unwrap().get()
    ));
    assert_eq!(replica.version(), pin.version());
    assert!(matches!(
        target.take_over_replica(&head, &replica),
        Err(SessionError::StateConflict(StateConflict::Busy))
    ));
    drop(ticket);
    let moved = target.take_over_replica(&head, &replica)?;
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    assert_eq!(moved.version()?, *pin.version());
    drop((head, pin, replica, target));
    let mut values = [0; 4];
    moved.pin()?.get().read(&mut [output(&mut values)])?;
    assert_eq!(values, [11; 4]);
    Ok(())
}

#[test]
fn checkpoint_allocates_all_fields_before_read_and_releases_partial_writes() -> Result<()> {
    use std::cell::Cell;
    struct FailOnce(Cell<usize>);
    impl FeedbackSnapshot for FailOnce {
        fn read(&self, out: &mut [TensorMut]) -> EpResult<()> {
            let attempt = self.0.get();
            self.0.set(attempt + 1);
            nxrt_ep_api::tensor::host::write_dense_bytes(&mut out[0], &[1; 16])?;
            if attempt == 0 {
                return Err(EpError::KernelFailed("failure after first field".into()));
            }
            nxrt_ep_api::tensor::host::write_dense_bytes(&mut out[1], &[2; 16])
        }
    }

    let owner = BundleOwner::new();
    let names = ["a", "b"];
    let bindings = names.map(|input| FixedBundleBinding {
        input,
        slot: input,
        owner: &owner,
    });
    let plan = bound(&names, &bindings)?;
    let head = StateHandle::new(plan.origin.version(Box::new(FailOnce(Cell::new(0)))));
    let pin = head.pin()?;
    let (cpu, _, _, memory) = crate::host_tensor_tests::fixture(32);
    let host = HostTensorAllocator::new(cpu)?;
    let held = host.zeros(Float32, vec![1])?;
    let refused = pin
        .host_checkpoint(&host, 32)
        .err()
        .expect("second allocation");
    assert!(
        matches!(
            refused,
            SessionError::CheckpointAllocation {
                index: 1,
                bytes: 32,
                ..
            }
        ),
        "{refused}"
    );
    assert!(std::error::Error::source(&refused).is_some());
    assert_eq!(memory.retained_bytes(), 0);
    drop(held);
    memory.trim_idle(u64::MAX)?;

    // Only now can the provider see the destinations. It dirties the
    // first field before failing. Retry from the same device pin.
    let failed = pin.host_checkpoint(&host, 32).err().expect("provider read");
    assert!(
        failed.to_string().contains("failure after first field"),
        "{failed}"
    );
    assert_eq!(memory.retained_bytes(), 0);
    assert_eq!(head.version()?, *pin.version());
    let cut = pin.host_checkpoint(&host, 32)?;
    assert_eq!(cut.version(), pin.version());
    for (name, byte) in [("a", 1), ("b", 2)] {
        let fields = cut
            .get()
            .get(name)?
            .export_fields_in(&HostTensorAllocator::standalone())?;
        assert_eq!(fields[0].1.as_bytes(), &[byte; 16]);
    }
    Ok(())
}

#[test]
fn checkpoint_reorders_by_slot_and_requires_the_entire_authorized_set() -> Result<()> {
    let allocator = HostTensorAllocator::new(Arc::new(CpuExecutionProvider::new().unwrap()))?;
    let owner = BundleOwner::new();
    let a = FixedBundleBinding {
        input: "a",
        slot: "left",
        owner: &owner,
    };
    let b = FixedBundleBinding {
        input: "b",
        slot: "right",
        owner: &owner,
    };
    for bindings in [
        vec![a],
        vec![a, a],
        vec![a, FixedBundleBinding { slot: "left", ..b }],
        vec![a, b],
    ] {
        assert!(bound(&["a", "c"], &bindings).is_err());
    }
    let mut first = bound(&["a", "b"], &[b, a])?;
    let left = [0x80000000, 0x7fc01234, 1, 0x7f800000];
    let right = [0, 1, 2, 3];
    let head = StateHandle::new(first.seed(&[view(&left), view(&right)])?);
    let pin = head.pin()?;
    drop(first);
    let checkpoint = pin.host_checkpoint(&allocator, 32)?;
    let upload = FixedBundleUpload::KeepHost { max_bytes: 32 };
    let wrong = BundleOwner::new();
    let mut foreign = bound(&["a", "b"], &[a, FixedBundleBinding { owner: &wrong, ..b }])?;
    assert!(foreign.try_share(&pin).is_err());
    let mut reordered = bound(&["b", "a"], &[FixedBundleBinding { owner: &wrong, ..a }, b])?;
    let ticket = head.reserve(pin.version())?;
    let err = reordered.plan_step(ticket).err().unwrap();
    assert!(
        err.to_string().contains("left") && err.to_string().contains("foreign TensorBundle"),
        "{err}"
    );
    let reason = foreign
        .take_over_checkpoint(&head, &checkpoint, upload)
        .err()
        .unwrap();
    assert!(
        reason.to_string().contains("foreign TensorBundle"),
        "{reason}"
    );
    let mut partial = bound(&["a"], &[a])?;
    assert!(partial.try_share(&pin).is_err());
    assert!(
        partial
            .take_over_checkpoint(&head, &checkpoint, upload)
            .is_err()
    );
    let mut second = bound(&["z", "a"], &[a, FixedBundleBinding { input: "z", ..b }])?;
    assert!(second.try_share(&pin)?.is_none());
    let writer = head.reserve(pin.version())?;
    assert!(matches!(
        second.take_over_checkpoint(&head, &checkpoint, upload),
        Err(SessionError::StateConflict(StateConflict::Busy))
    ));
    drop(writer);
    let moved = second.take_over_checkpoint(&head, &checkpoint, upload)?;
    assert_eq!(moved.version()?, *pin.version());
    let retained = moved.pin()?.host_standby().unwrap();
    assert!(std::ptr::eq(retained.get(), checkpoint.get()));
    // Capture the retained Host fields in the receiver's opposite order.
    // Check both names and raw bits, including the NaN payload.
    let copy = moved.pin()?.host_checkpoint(&allocator, 32)?;
    assert_eq!(copy.version(), retained.version());
    for name in ["left", "right"] {
        let saved = retained.get().get(name)?.export_fields_in(&allocator)?;
        let fresh = copy.get().get(name)?.export_fields_in(&allocator)?;
        assert_eq!(fresh[0].1.as_bytes(), saved[0].1.as_bytes());
    }
    assert_eq!(head.version(), Err(StateConflict::Revoked));
    let mut x = [0; 4];
    let mut y = [0; 4];
    moved
        .pin()?
        .get()
        .read(&mut [output(&mut x), output(&mut y)])?;
    assert_eq!((x, y), (right, left));
    Ok(())
}

#[test]
fn prepared_replica_moves_only_the_matching_idle_writer() -> Result<()> {
    let host = HostTensorAllocator::standalone();
    let owner = BundleOwner::new();
    let bindings = [FixedBundleBinding {
        input: "a",
        slot: "left",
        owner: &owner,
    }];
    let mut original = bound(&["a"], &bindings)?;
    let mut target = bound(&["a"], &bindings)?;
    let head = StateHandle::new(original.seed(&[view(&[7; 4])])?);
    let alias = head.clone();
    let old = head.pin()?;
    let cut = old.host_checkpoint(&host, 16)?;
    let ticket = head.reserve(old.version())?;
    let replica = target.replicate(&cut, FixedBundleUpload::KeepHost { max_bytes: 16 })?;
    // Even the same provider, schema, owner and epoch cannot bind another
    // program's bank. Preparing a replica never displaces an active writer.
    let error = original.take_over_replica(&head, &replica).err().unwrap();
    assert!(
        error.to_string().contains("foreign fixed bundle"),
        "{error}"
    );
    assert!(matches!(
        target.take_over_replica(&head, &replica),
        Err(SessionError::StateConflict(StateConflict::Busy))
    ));
    ticket.ensure_active()?;
    drop(ticket);
    let fork = cut.fork();
    assert!(matches!(
        target.take_over_replica(&fork, &replica),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    assert_eq!(fork.version()?.epoch(), 0);
    drop(original);
    let moved = target.take_over_replica(&head, &replica)?;
    assert_eq!(alias.version(), Err(StateConflict::Revoked));
    assert!(std::ptr::eq(moved.pin()?.get(), replica.get()));
    assert!(std::ptr::eq(
        moved.pin()?.host_standby().unwrap().get(),
        cut.get()
    ));
    assert!(matches!(
        target.take_over_replica(&alias, &replica),
        Err(SessionError::StateConflict(StateConflict::Revoked))
    ));
    let cpu = cut.take_over_fixed(&moved)?;
    let newer = cpu.reserve(cut.version())?.publish(cut.get().clone())?;
    // Identical bytes at another epoch cannot revive the old bank.
    assert!(matches!(
        target.take_over_replica(&cpu, &replica),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert_eq!(cpu.version()?, newer);
    let mut data = [0; 4];
    old.get().read(&mut [output(&mut data)])?;
    assert_eq!(data, [7; 4]);
    Ok(())
}

#[test]
fn replication_preserves_the_selected_branch_and_does_not_move_a_writer() -> Result<()> {
    let host = HostTensorAllocator::new(Arc::new(CpuExecutionProvider::new().unwrap()))?;
    let owner = BundleOwner::new();
    let mut plan = bound(
        &["a"],
        &[FixedBundleBinding {
            input: "a",
            slot: "left",
            owner: &owner,
        }],
    )?;
    let seed = plan.seed(&[view(&[4; 4])])?.with_host_standby(&host, 16)?;
    let parent = StateHandle::new(seed);
    let origin = parent.pin()?.host_standby().unwrap();
    let (child, point) = origin.fork_for_promotion();
    let (sibling, other) = origin.fork_for_promotion();
    let selected = child.pin()?;
    let newer = child
        .reserve(selected.version())?
        .publish(selected.get().clone())?;
    let busy = child.reserve(&newer)?;
    let upload = FixedBundleUpload::KeepHost { max_bytes: 16 };
    let short = FixedBundleUpload::KeepHost { max_bytes: 15 };
    plan.kernel = Box::new(Driver::new(
        STORAGE,
        Some(Box::new(|| {
            Err(EpError::KernelFailed("upload fault".into()))
        })),
    ));
    let err = plan.replicate(&selected, short).err().unwrap();
    assert!(err.to_string().contains("limit 15"), "{err}");
    let err = plan.replicate(&selected, upload).err().unwrap();
    assert!(err.to_string().contains("upload fault"), "{err}");
    let replica = plan.replicate(&selected, upload)?;
    assert_eq!(replica.version(), selected.version());
    busy.ensure_active()?;
    assert_eq!(child.version()?, newer);
    assert_eq!(parent.version()?, *origin.version());
    assert!(matches!(
        parent.reserve(other.parent())?.promote(&other, &replica),
        Err(StateConflict::WrongBranch)
    ));
    let winner = parent.reserve(point.parent())?.promote(&point, &replica)?;
    let standby = winner.host_standby().unwrap();
    assert_eq!(standby.version(), winner.version());
    assert!(std::ptr::eq(standby.get(), selected.get()));
    assert!(matches!(
        parent.reserve(winner.version())?.promote(&point, &replica),
        Err(StateConflict::Stale { .. })
    ));
    assert!(matches!(
        selected.take_over_fixed(&parent),
        Err(SessionError::StateConflict(StateConflict::Foreign))
    ));
    let fork = replica.fork();
    let copy = fork.pin()?.host_standby().unwrap();
    assert_eq!(copy.version(), &fork.version()?);
    assert_ne!(copy.version(), selected.version());
    assert!(std::ptr::eq(copy.get(), standby.get()));
    assert_eq!(sibling.version()?.epoch(), 0);
    Ok(())
}

#[test]
fn standby_and_device_share_one_publication_decision() -> Result<()> {
    struct ReadOnce {
        used: std::cell::Cell<bool>,
        byte: u8,
        cancel: Option<WriteCancellation>,
    }
    impl FeedbackSnapshot for ReadOnce {
        fn read(&self, out: &mut [TensorMut]) -> EpResult<()> {
            assert!(!self.used.replace(true), "read back twice");
            nxrt_ep_api::tensor::host::write_dense_bytes(&mut out[0], &[self.byte; 16])?;
            if let Some(cancel) = &self.cancel {
                assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
            }
            Ok(())
        }
    }
    let host = HostTensorAllocator::new(Arc::new(CpuExecutionProvider::new().unwrap()))?;
    let owner = BundleOwner::new();
    let mut plan = bound(
        &["a"],
        &[FixedBundleBinding {
            input: "a",
            slot: "left",
            owner: &owner,
        }],
    )?;
    let candidate = |byte, cancel| {
        plan.origin.version(Box::new(ReadOnce {
            used: false.into(),
            byte,
            cancel,
        }))
    };
    let head = StateHandle::new(candidate(1, None).with_host_standby(&host, 16)?);
    let base = head.pin()?.host_standby().unwrap();
    for limit in [15, 16] {
        let write = head.reserve(base.version())?;
        let receipt = write.receipt();
        let attempt = || -> Result<()> {
            let failed = plan.origin.version(Box::new(Snapshot(Arc::from([]))));
            write.publish(failed.with_host_standby(&host, limit)?)?;
            Ok(())
        };
        let err = attempt().unwrap_err();
        let reason = if limit < 16 { "limit 15" } else { "read fault" };
        assert!(err.to_string().contains(reason), "{err}");
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    }
    let late = head.reserve(base.version())?;
    let stale = candidate(2, Some(late.cancellation())).with_host_standby(&host, 16)?;
    let write = head.reserve(base.version())?;
    let ready = candidate(7, None)
        .with_host_standby(&host, 16)?
        .with_host_standby(&host, 16)?;
    let committed = write.publish(ready)?;
    assert_eq!(late.publish(stale), Err(StateConflict::Cancelled));
    assert_eq!(committed.epoch(), 1);
    assert!(base.take_over_fixed(&head).is_err());
    let cut = head.pin()?.host_standby().unwrap();
    assert_eq!(cut.version(), &committed);
    // ReadOnce would panic on another provider read. A fresh checkpoint
    // pays for its own Host backing even when it can use the standby.
    let (cpu, _manager, _governor, memory) = crate::host_tensor_tests::fixture(16);
    let target = HostTensorAllocator::new(cpu)?;
    assert!(head.pin()?.host_checkpoint(&target, 15).is_err());
    let held = target.zeros(Float32, vec![1])?;
    assert!(matches!(
        head.pin()?.host_checkpoint(&target, 16),
        Err(SessionError::CheckpointAllocation {
            index: 0,
            bytes: 16,
            ..
        })
    ));
    drop(held);
    memory.trim_idle(u64::MAX)?;
    let copy = head.pin()?.host_checkpoint(&target, 16)?;
    assert_eq!(copy.version(), cut.version());
    assert!(!std::ptr::eq(copy.get(), cut.get()));
    assert_eq!(
        copy.get().get("left")?.export_fields_in(&host)?[0]
            .1
            .as_bytes(),
        &[7; 16]
    );
    let cpu = cut.take_over_fixed(&head)?;
    let resumed =
        plan.take_over_host(&cpu, &cut, FixedBundleUpload::DeviceOnly { max_bytes: 16 })?;
    let mut data = [0; 4];
    resumed.pin()?.get().read(&mut [output(&mut data)])?;
    assert_eq!(data, [0x07070707; 4]);
    assert!(resumed.pin()?.host_standby().is_none());
    Ok(())
}

#[test]
fn failed_upload_and_commit_during_upload_leave_the_host_writer_intact() -> Result<()> {
    let host = HostTensorAllocator::new(Arc::new(CpuExecutionProvider::new().unwrap()))?;
    let owner = BundleOwner::new();
    let mut receiver = bound(
        &["a"],
        &[FixedBundleBinding {
            input: "a",
            slot: "left",
            owner: &owner,
        }],
    )?;
    let upload = FixedBundleUpload::KeepHost { max_bytes: 16 };
    let snapshot = receiver.seed(&[view(&[1; 4])])?;
    let fixed = StateHandle::new(snapshot);
    let cut = fixed.pin()?.host_checkpoint(&host, 16)?;
    let head: StateHandle<StateSlots> = cut.take_over_fixed(&fixed)?;
    receiver.kernel = Box::new(Driver::new(
        STORAGE,
        Some(Box::new(|| {
            Err(EpError::KernelFailed("upload fault".into()))
        })),
    ));
    let err = receiver.take_over_host(&head, &cut, upload).err().unwrap();
    assert!(err.to_string().contains("upload fault"), "{err}");
    assert_eq!(head.version()?, *cut.version());
    // Reenter from the EP between the preflight and the final move. The
    // coordinator must hold no lock during upload and must recheck the pin.
    let alias = head.clone();
    receiver.kernel = Box::new(Driver::new(
        STORAGE,
        Some(Box::new(move || {
            let old = alias.pin().unwrap();
            alias
                .reserve(old.version())
                .unwrap()
                .publish(old.get().clone())
                .unwrap();
            Ok(())
        })),
    ));
    assert!(matches!(
        receiver.take_over_host(&head, &cut, upload),
        Err(SessionError::StateConflict(StateConflict::Stale { .. }))
    ));
    assert_eq!(head.version()?.epoch(), 1);
    let latest = head.pin()?;
    let recovered = receiver.take_over_host(&head, &latest, upload)?;
    let retained = recovered.pin()?.host_standby().unwrap();
    assert!(std::ptr::eq(retained.get(), latest.get()));
    assert_eq!(recovered.version()?.epoch(), 1);
    Ok(())
}
