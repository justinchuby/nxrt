//! Real Native CPU phases sharing one ledger and, optionally, one scratch pool.
//! Two Softmax nodes stage the same 12 FP32 elements per batch row.
use super::*;
use nxrt_ep_cpu::{CpuExecutionProvider, CpuMemoryResources, DerivedWeightMemory};
use nxrt_memory_api::{AllocationIdentity, MemoryRole};
use nxrt_session::{
    SharedWeightGroup,
    state::{
        FeedbackSession, GraphStateBinding, StateDecision, StateExtent, TensorSlot, TensorStateSpec,
    },
};

const SMALL: u64 = 48;
const LARGE: u64 = 96;

struct Pair {
    manager: ProcessMemoryManager,
    books: Arc<LedgerGovernor>,
    pools: [HostWorkspacePool; 2],
    group: SharedWeightGroup,
}

impl Pair {
    fn new(shared: bool, budget: u64) -> Self {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            budget,
            0,
        )));
        let pool = || HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let first = pool();
        let second = if shared { first.clone() } else { pool() };
        Self {
            manager,
            books,
            pools: [first, second],
            group: SharedWeightGroup::new("softmax-siblings"),
        }
    }

    fn session(&self, index: usize) -> InferenceSession {
        let resources = CpuMemoryResources::new(
            DerivedWeightMemory::governed(self.books.as_ref(), HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(self.pools[index].clone())
        .unwrap();
        let cpu = CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        InferenceSession::builder()
            .model_bytes(model(29, DataType::Float16))
            .weight_sharing_group(&self.group)
            .execution_provider(Arc::new(cpu))
            .build()
            .unwrap()
    }

    fn feedback(&self, index: usize, spec: &TensorStateSpec) -> FeedbackSession {
        self.session(index)
            .bind_state(
                spec,
                &[GraphStateBinding {
                    slot: "field",
                    input: "X",
                    output: "Y",
                }],
            )
            .unwrap()
    }

    fn owners(&self, expected: u64) -> Vec<AllocationIdentity> {
        assert_eq!(self.manager.process_used(Tier::Host), expected);
        assert_eq!(self.books.used(Tier::Host), expected);
        self.manager
            .snapshot()
            .unwrap()
            .allocations
            .into_iter()
            .map(|a| {
                assert_eq!(a.role, MemoryRole::Workspace { step_scoped: true });
                a.identity
            })
            .collect()
    }

    fn drain(&self) {
        for pool in &self.pools {
            pool.trim_idle(u64::MAX).unwrap();
        }
        assert!(self.owners(0).is_empty());
    }
}

fn half_tensor(rows: usize, values: &[f32]) -> Tensor {
    Tensor::from_raw(
        DataType::Float16,
        vec![rows, 3, 4],
        &values
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

fn input(rows: usize) -> Tensor {
    half_tensor(
        rows,
        &(0..rows * 12)
            .map(|i| (i as f32 * 0.31).sin() * 3.)
            .collect::<Vec<_>>(),
    )
}

// Independent FP64 reduction with half rounding at each graph edge.
fn oracle(input: &Tensor) -> Tensor {
    let rows = input.shape[0];
    let mut values = input
        .as_bytes()
        .chunks_exact(2)
        .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect::<Vec<_>>();
    for axis in [1, 2] {
        values = reference(&values, [rows, 3, 4], false, axis)
            .into_iter()
            .map(|v| f16::from_f32(v).to_f32())
            .collect();
    }
    half_tensor(rows, &values)
}

#[test]
fn completed_scratch_is_reusable_before_a_feedback_decision_and_rollback_isolated() {
    for shared in [true, false] {
        let peak = if shared { LARGE } else { LARGE + SMALL };
        let pair = Pair::new(shared, LARGE + SMALL);
        let spec = TensorStateSpec::new(
            &pair.group,
            vec![TensorSlot {
                name: "field".into(),
                dtype: DataType::Float16,
                shape: vec![
                    StateExtent::AtMost(2),
                    StateExtent::Fixed(3),
                    StateExtent::Fixed(4),
                ],
            }],
        )
        .unwrap();
        let mut a = pair.feedback(0, &spec);
        let mut b = pair.feedback(1, &spec);
        let large = spec.start(vec![("field", input(2))]).unwrap();
        let small = spec.start(vec![("field", input(1))]).unwrap();
        let before = large.pin().unwrap();
        let expected = oracle(&input(2));
        #[allow(
            clippy::result_large_err,
            reason = "the decision callback must return SessionError"
        )]
        let aborted = a
            .run_with_decision(large.reserve(before.version()).unwrap(), &[], |candidate| {
                let owners = pair.owners(LARGE);
                assert_eq!(owners.len(), 1);
                // While A still holds its write ticket and candidate, B may reuse
                // completed scratch. Its committed state must outlive both plans.
                let next = b.run(small.reserve(&small.version().unwrap()).unwrap(), &[])?;
                assert_eq!(
                    next.state.get().get("field").unwrap().as_bytes(),
                    oracle(&input(1)).as_bytes()
                );
                let now = pair.owners(peak);
                assert_eq!(now.len(), if shared { 1 } else { 2 });
                assert!(now.contains(&owners[0]));
                assert_eq!(candidate[0].as_bytes(), expected.as_bytes());
                Ok(StateDecision::Abort)
            })
            .unwrap();
        assert!(aborted.is_none());
        let next = a
            .run(large.reserve(before.version()).unwrap(), &[])
            .unwrap();
        assert_eq!(
            next.state.get().get("field").unwrap().as_bytes(),
            expected.as_bytes()
        );
        drop((a, b));
        pair.drain();
        assert_eq!(
            small.pin().unwrap().get().get("field").unwrap().as_bytes(),
            oracle(&input(1)).as_bytes()
        );
        assert_eq!(
            before.get().get("field").unwrap().as_bytes(),
            input(2).as_bytes()
        );
    }
}

#[test]
fn active_sibling_blocks_growth_but_release_allows_exact_retry() {
    let pair = Pair::new(true, LARGE);
    let mut a = pair.session(0);
    let mut b = pair.session(1);
    let small = input(1);
    let large = input(2);
    let x = [("X", &small)];
    let y = [("X", &large)];
    a.set_main_exec_pin_workspace_lane(true);
    let held = a.run(&x).unwrap();
    let first = pair.owners(SMALL);
    assert_eq!(first.len(), 1);
    let error = b.prepare_with_device_bindings(&y, &mut []).unwrap_err();
    assert!(
        error.to_string().contains("cannot reserve 96 bytes"),
        "{error}"
    );
    assert_eq!(pair.owners(SMALL), first);
    assert_eq!(a.run(&x).unwrap()[0].as_bytes(), oracle(&small).as_bytes());
    assert_eq!(pair.owners(SMALL), first);
    a.set_main_exec_pin_workspace_lane(false);
    a.run(&x).unwrap();
    b.prepare_with_device_bindings(&y, &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    let grown = pair.owners(LARGE);
    assert_eq!(grown.len(), 1);
    assert_ne!(grown, first);
    assert_eq!(b.run(&y).unwrap()[0].as_bytes(), oracle(&large).as_bytes());
    assert_eq!(a.run(&x).unwrap()[0].as_bytes(), oracle(&small).as_bytes());
    assert_eq!(pair.owners(LARGE), grown);
    pair.drain();
    assert_eq!(held[0].as_bytes(), oracle(&small).as_bytes());
}

#[path = "probe.rs"]
mod probe;
