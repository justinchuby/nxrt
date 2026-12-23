use half::f16;
use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, NodeId};
use nxrt_memory_api::{DeviceKey, Tier};
use nxrt_memory_governor::{
    HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};
use nxrt_session::{InferenceSession, Tensor};
use std::sync::Arc;

fn model(opset: u64, dtype: DataType) -> Vec<u8> {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), opset);
    let shape = (0..3)
        .map(|i| Dim::Symbolic(graph.create_symbol(Some(format!("d{i}")))))
        .collect::<Vec<_>>();
    let x = graph.create_named_value("X", dtype, shape.clone());
    let first = graph.create_named_value("first", dtype, shape.clone());
    let y = graph.create_named_value("Y", dtype, shape);
    graph.add_input(x);
    graph.add_output(y);
    for (id, input, output, axis) in [(0, x, first, 1), (1, first, y, -1)] {
        let mut node = Node::new(NodeId(id), "Softmax", vec![Some(input)], vec![output]);
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        graph.insert_node(node);
    }
    nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap()
}

fn reference(values: &[f32], shape: [usize; 3], legacy: bool, axis: usize) -> Vec<f32> {
    let count = values.len();
    (0..count)
        .map(|flat| {
            let coords = |j: usize| {
                [
                    j / (shape[1] * shape[2]),
                    (j / shape[2]) % shape[1],
                    j % shape[2],
                ]
            };
            let c = coords(flat);
            let group = |j: usize| {
                let other = coords(j);
                (0..3).all(|d| d == axis || (legacy && d > axis) || c[d] == other[d])
            };
            let max = (0..count)
                .filter(|&j| group(j))
                .map(|j| f64::from(values[j]))
                .fold(f64::NEG_INFINITY, f64::max);
            let sum = (0..count)
                .filter(|&j| group(j))
                .map(|j| (f64::from(values[j]) - max).exp())
                .sum::<f64>();
            ((f64::from(values[flat]) - max).exp() / sum) as f32
        })
        .collect()
}

#[test]
fn auto_conversion_preserves_legacy_softmax_across_dynamic_shapes() {
    let mut session = InferenceSession::builder()
        .model_bytes(model(11, DataType::Float32))
        .build()
        .unwrap();
    for shape in [[2, 3, 4], [1, 2, 5]] {
        let values = (0..shape.iter().product())
            .map(|i| (i as f32 * 0.175).cos())
            .collect::<Vec<_>>();
        let x = Tensor::from_f32(&shape, &values).unwrap();
        let output = session.run(&[("X", &x)]).unwrap();
        let expected = reference(&reference(&values, shape, true, 1), shape, true, 2);
        assert_eq!(output[0].shape, shape);
        for (actual, want) in output[0].to_vec_f32().iter().zip(expected) {
            assert!(
                (actual - want).abs() < 3e-6,
                "{shape:?}: {actual} vs {want}"
            );
        }
    }
}

#[test]
fn softmax_shares_one_peak_refuses_unfunded_staging_and_readmits_after_trim() {
    // Dense f32 and f64 views can write directly. Only the f16 graph
    // needs a shared f32 workspace for the two Softmax calls.
    for opset in [13, 29] {
        for (dtype, budget) in [
            (DataType::Float32, 0u64),
            (DataType::Float64, 0),
            (DataType::Float16, 95),
            (DataType::Float16, 96),
        ] {
            let staged = dtype == DataType::Float16;
            let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                budget,
                0,
            )));
            let manager = ProcessMemoryManager::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
            let resources = nxrt_ep_cpu::CpuMemoryResources::new(
                nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
                    .unwrap(),
                Default::default(),
            )
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
            let cpu =
                nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
            let mut session = InferenceSession::builder()
                .model_bytes(model(opset, dtype))
                .execution_provider(Arc::new(cpu))
                .build()
                .unwrap();
            let mut identity = None;
            for (iteration, shape) in [[2, 3, 4], [1, 2, 5], [2, 3, 4]].into_iter().enumerate() {
                let values = (0..shape.iter().product())
                    .map(|i| (i as f32 * 0.175).cos() * 2. + iteration as f32 * 0.25)
                    .collect::<Vec<_>>();
                let round = |v| if staged { f16::from_f32(v).to_f32() } else { v };
                let x = match dtype {
                    DataType::Float32 => Tensor::from_f32(&shape, &values),
                    DataType::Float64 => Tensor::from_raw(
                        dtype,
                        shape.to_vec(),
                        &values
                            .iter()
                            .flat_map(|&v| f64::from(v).to_le_bytes())
                            .collect::<Vec<_>>(),
                    ),
                    DataType::Float16 => Tensor::from_raw(
                        dtype,
                        shape.to_vec(),
                        &values
                            .iter()
                            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                            .collect::<Vec<_>>(),
                    ),
                    _ => unreachable!(),
                }
                .unwrap();
                let inputs = [("X", &x)];
                if staged && budget < 96 {
                    let prepare = session
                        .prepare_with_device_bindings(&inputs, &mut [])
                        .unwrap_err();
                    let run = session.run(&inputs).unwrap_err();
                    for error in [prepare, run] {
                        assert!(
                            error.to_string().contains("cannot reserve 96 bytes"),
                            "{error}"
                        );
                    }
                    assert!(manager.snapshot().unwrap().allocations.is_empty());
                    assert_eq!(books.used(Tier::Host), 0);
                    break;
                }
                let report = session
                    .prepare_with_device_bindings(&inputs, &mut [])
                    .unwrap();
                if !staged {
                    assert!(matches!(
                        report,
                        nxrt_session::WorkspacePreparationReport::Deferred { .. }
                    ));
                } else {
                    assert_eq!(
                        report.require_complete().unwrap().step().capacity.minimum(),
                        (shape.iter().product::<usize>() * 4) as u64
                    );
                }
                // The serialized input and both graph edges round to their storage dtype.
                let input = values.into_iter().map(round).collect::<Vec<_>>();
                let first = reference(&input, shape, false, 1)
                    .into_iter()
                    .map(round)
                    .collect::<Vec<_>>();
                let expected = reference(&first, shape, false, 2)
                    .into_iter()
                    .map(round)
                    .collect::<Vec<_>>();
                for _ in 0..2 {
                    let outputs = session.run(&inputs).unwrap();
                    assert_eq!(outputs[0].dtype, dtype);
                    let actual = match dtype {
                        DataType::Float32 => outputs[0].to_vec_f32(),
                        DataType::Float64 => outputs[0]
                            .as_bytes()
                            .chunks_exact(8)
                            .map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32)
                            .collect(),
                        DataType::Float16 => outputs[0]
                            .as_bytes()
                            .chunks_exact(2)
                            .map(|b| f16::from_le_bytes(b.try_into().unwrap()).to_f32())
                            .collect(),
                        _ => unreachable!(),
                    };
                    assert_eq!(actual.len(), expected.len());
                    for (&actual, want) in actual.iter().zip(&expected) {
                        assert!(
                            (actual - want).abs() < 3e-6,
                            "opset={opset} dtype={dtype:?} shape={shape:?} {actual} vs {want}"
                        );
                    }
                    let snapshot = manager.snapshot().unwrap();
                    if !staged {
                        assert!(snapshot.allocations.is_empty());
                        assert_eq!(books.used(Tier::Host), 0);
                        continue;
                    }
                    assert_eq!(snapshot.allocations.len(), 1);
                    assert_eq!(
                        snapshot.allocations[0].identity,
                        *identity.get_or_insert(snapshot.allocations[0].identity)
                    );
                    assert_eq!(books.used(Tier::Host), 96);
                }
                if iteration == 1 {
                    pool.trim_idle(u64::MAX).unwrap();
                    assert_eq!(books.used(Tier::Host), 0);
                    identity = None;
                }
            }
            drop(session);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
        }
    }
}

#[path = "softmax_workspace/siblings.rs"]
mod siblings;
