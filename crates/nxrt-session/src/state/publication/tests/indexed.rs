//! A caller selects authorized corrections. Sessions share the frozen table.
use super::*;
use crate::{InferenceSession, SessionBuilder, SharedWeightGroup, Tensor};
use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use nxrt_ir::{DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use nxrt_memory_api::DeviceKey;
use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
use std::collections::HashMap;

const ROWS: usize = 32768;

fn ranker(group: &SharedWeightGroup, profile: &str) -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let table = graph.create_named_value("table", DataType::Float32, static_shape([ROWS, 2]));
    let ids = graph.create_named_value("ids", DataType::Int64, static_shape([3]));
    let [rows, delta, out] = ["rows", "delta", "out"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([3, 2])));
    graph.set_initializer(
        table,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![ROWS, 2],
            (0..ROWS)
                .flat_map(|i| [i as f32, -(i as f32)])
                .flat_map(f32::to_le_bytes)
                .collect(),
        ))),
    );
    graph.set_inputs(vec![ids, delta]);
    for (op, a, b, y) in [("Gather", table, ids, rows), ("Add", rows, delta, out)] {
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![y]));
    }
    graph.set_outputs(vec![out]);

    // Governed payload memory cannot stage a full 256 KiB table.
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
    SessionBuilder::new()
        .weight_sharing_group(group)
        .weight_sharing_profile_name(profile)
        .execution_provider(Arc::new(cpu))
        .model_graph(graph, Default::default())
        .build()
        .unwrap()
}

type Corrections = HashMap<i64, StateHandle<[f32; 2]>>;

struct Selection {
    ids: [i64; 3],
    pins: Vec<VersionPin<[f32; 2]>>,
}

impl Selection {
    fn read(allowed: &Corrections, ids: [i64; 3]) -> Option<Self> {
        let handles = ids
            .iter()
            .map(|id| allowed.get(id))
            .collect::<Option<Vec<_>>>()?;
        let pins = StateHandle::pin_many(&handles).unwrap();
        Some(Self { ids, pins })
    }

    fn run(&self, session: &mut InferenceSession) -> Vec<f32> {
        let ids = Tensor::from_i64(&[3], &self.ids).unwrap();
        let values: Vec<_> = self.pins.iter().flat_map(|p| *p.get()).collect();
        let delta = Tensor::from_f32(&[3, 2], &values).unwrap();
        session.run(&[("ids", &ids), ("delta", &delta)]).unwrap()[0].to_vec_f32()
    }
}

#[test]
fn pin_many_keeps_sparse_updates_separate_from_shared_embeddings() {
    let group = SharedWeightGroup::new("embeddings");
    let mut first = ranker(&group, "first");
    let mut second = ranker(&group, "second");
    assert_eq!(group.stats().deduplicated_bytes_saved, (ROWS * 8) as u64);

    let rows = Corrections::from([
        (2, StateHandle::new([1., 0.])),
        (9000, StateHandle::new([0., 2.])),
    ]);
    let ids = [9000, 2, 9000];
    assert!(Selection::read(&rows, [9000, 3, 2]).is_none());
    let before = Selection::read(&rows, ids).unwrap();
    let expected = [9000., -8998., 3., -2., 9000., -8998.];
    assert_eq!(before.run(&mut first), expected);
    let old = before.pins[0].version();
    let update = rows[&9000].reserve(old).unwrap();
    assert!(matches!(rows[&9000].reserve(old), Err(StateConflict::Busy)));
    assert!(matches!(rows[&2].reserve(old), Err(StateConflict::Foreign)));
    let independent = rows[&2].reserve(before.pins[1].version()).unwrap();
    update.publish([4., 0.]).unwrap();
    drop(independent);
    assert!(matches!(
        rows[&9000].reserve(old),
        Err(StateConflict::Stale { .. })
    ));
    assert_eq!(before.run(&mut second), expected);
    let after = Selection::read(&rows, ids).unwrap();
    assert_eq!(
        after.run(&mut second),
        [9004., -9000., 3., -2., 9004., -9000.]
    );
    assert_eq!(after.pins[1].version(), before.pins[1].version());
}
