//! Opt-in release benchmark. Run with the shared host lock, `--release`,
//! `--features fusion-ablation --test packed_fusion_perf`, and `-- --ignored --nocapture`.
use nxrt_ep_api::ExecutionProvider;
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef,
    dequantize_packed::Format, static_shape,
};
use nxrt_optimizer::ablation::{Ablation, Fusion};
use nxrt_session::{InferenceSession, Tensor};
use std::sync::Arc;

#[path = "support/ablation.rs"]
mod ablation;

fn constant(g: &mut Graph, dtype: DataType, shape: &[usize], bytes: Vec<u8>) -> ValueId {
    let id = g.create_value(dtype, static_shape(shape.iter().copied()));
    g.set_initializer(
        id,
        WeightRef::Inline(TensorData::from_raw(dtype, shape.to_vec(), bytes).into()),
    );
    id
}

#[derive(Clone, Copy, Debug)]
enum Workload {
    MatMul(usize),
    Gather,
    Grouped { repeated: bool },
}

fn fixture(
    workload: Workload,
    format: Format,
    n: usize,
    k: usize,
) -> (Graph, Vec<(&'static str, Tensor)>, usize) {
    let (width, bytes) = format.block();

    let (shape, output, inputs, op) = match workload {
        Workload::MatMul(m) => (
            vec![n, k],
            vec![m, n],
            vec![("A", Tensor::from_f32(&[m, k], &vec![0.125; m * k]).unwrap())],
            "MatMul",
        ),
        Workload::Gather => (
            vec![8192, k],
            vec![4, k],
            vec![("I", Tensor::from_i64(&[4], &[8191, 200, -2, 0]).unwrap())],
            "Gather",
        ),
        Workload::Grouped { repeated } => (
            vec![8, 512, k],
            vec![4, 2, 512],
            vec![
                ("A", Tensor::from_f32(&[4, k], &vec![0.125; 4 * k]).unwrap()),
                (
                    "I",
                    Tensor::from_i64(
                        &[4, 2],
                        if repeated {
                            &[0, 7, 0, 7, 0, 7, 0, 7]
                        } else {
                            &[0, 7, 1, 6, 2, 5, 3, 4]
                        },
                    )
                    .unwrap(),
                ),
            ],
            "GroupedMatMul",
        ),
    };
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    let ids: Vec<_> = inputs
        .iter()
        .map(|(name, tensor)| {
            let id = g.create_named_value(
                *name,
                tensor.dtype,
                static_shape(tensor.shape.iter().copied()),
            );
            g.add_input(id);
            id
        })
        .collect();
    let elements: usize = shape.iter().product();
    let mut packed = vec![0; elements / width * bytes];
    for (offset, lane) in packed.iter_mut().enumerate() {
        *lane = (offset % 61 + 17) as u8;
    }
    let packed_len = packed.len();
    let packed = constant(&mut g, DataType::Uint8, &[packed_len], packed);
    let decoded = g.create_value(DataType::Float32, static_shape(shape.iter().copied()));
    let mut dq = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(packed)],
        vec![decoded],
    );
    dq.attributes.insert(
        "format".into(),
        Attribute::String(format.name().as_bytes().to_vec()),
    );
    dq.attributes.insert(
        "shape".into(),
        Attribute::Ints(shape.iter().map(|&x| x as i64).collect()),
    );
    g.insert_node(dq);
    let weight = decoded;
    let node_inputs = match workload {
        Workload::MatMul(_) => {
            let rhs = g.create_value(DataType::Float32, static_shape([k, n]));
            g.insert_node(Node::new(
                NodeId(0),
                "Transpose",
                vec![Some(weight)],
                vec![rhs],
            ));
            vec![Some(ids[0]), Some(rhs)]
        }
        Workload::Gather => vec![Some(weight), Some(ids[0])],
        Workload::Grouped { .. } => vec![Some(ids[0]), Some(weight), Some(ids[1])],
    };
    let y = g.create_named_value("Y", DataType::Float32, static_shape(output));
    let mut node = Node::new(NodeId(0), op, node_inputs, vec![y]);
    if matches!(workload, Workload::Grouped { .. }) {
        node.attributes.insert("transB".into(), Attribute::Int(1));
    }
    g.insert_node(node);
    g.add_output(y);
    (g, inputs, 4 * elements)
}

fn measure(device: &str, provider: impl Fn(Ablation) -> Arc<dyn ExecutionProvider>) {
    use std::{hint::black_box, time::Instant};
    nxrt_session::diagnostics::enable_activation_memory_plan_for_process();
    for (workload, fused_op) in [
        (Workload::MatMul(1), "BlockQuantizedMatMul"),
        (Workload::MatMul(64), "BlockQuantizedMatMul"),
        (Workload::Gather, "DequantizePackedGather"),
        (Workload::Grouped { repeated: false }, "PackedGroupedMatMul"),
        (Workload::Grouped { repeated: true }, "PackedGroupedMatMul"),
    ] {
        for format in [Format::Q8_0, Format::Q4K] {
            let (g, inputs, decoded_bytes) = fixture(workload, format, 2048, 4096);
            let control = device == "cuda" && matches!(workload, Workload::MatMul(64));
            let rule = match workload {
                Workload::MatMul(_) => Fusion::AffineMatMul,
                Workload::Grouped { .. } => Fusion::PackedGrouped,
                Workload::Gather => Fusion::PackedGather,
            };
            let selected = !control;
            let (mut baseline, mut candidate) = ablation::pair(
                g,
                &provider,
                Ablation::default().without([rule]),
                "DequantizePacked",
                fused_op,
                selected,
            );
            let inputs: Vec<_> = inputs
                .iter()
                .map(|(name, tensor)| (*name, tensor))
                .collect();
            let actual = candidate.run(&inputs).unwrap();
            let reference = baseline.run(&inputs).unwrap();
            assert_eq!((actual.len(), reference.len()), (1, 1));
            let (a, b) = (&actual[0], &reference[0]);
            assert_eq!(a.shape, b.shape);
            assert_eq!(a.dtype, b.dtype);
            let (a, b) = (a.to_vec_f32(), b.to_vec_f32());
            assert!(!a.is_empty());
            assert_eq!(a.len(), b.len());
            assert!(
                a.iter()
                    .zip(&b)
                    .all(|(&x, &y)| (x - y).abs() <= 1e-4 * y.abs().max(1.0))
            );
            let mut tuned =
                if selected && format == Format::Q8_0 && matches!(workload, Workload::MatMul(_)) {
                    let mut graph = candidate.graph().clone();
                    let id = graph
                        .nodes()
                        .values()
                        .find(|node| node.op_type == fused_op)
                        .unwrap()
                        .id();
                    graph
                        .node_mut(id)
                        .attributes_mut()
                        .insert("format".into(), Attribute::String(b"q8_0".to_vec()));
                    let mut session = ablation::build(graph, provider(Ablation::default()));
                    assert_eq!(a, session.run(&inputs).unwrap()[0].to_vec_f32());
                    Some(session)
                } else {
                    None
                };
            let sample = |session: &mut InferenceSession| {
                let start = Instant::now();
                for _ in 0..3 {
                    black_box(session.run(&inputs).unwrap());
                }
                // Session::run returns host outputs, including CUDA readback.
                start.elapsed().as_secs_f64() * 1e3 / 3.0
            };
            sample(&mut baseline);
            sample(&mut candidate);
            if let Some(tuned) = &mut tuned {
                sample(tuned);
            }
            let (mut original, mut fused, mut tuned_ms) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..5 {
                if i % 2 == 0 {
                    original.push(sample(&mut baseline));
                    fused.push(sample(&mut candidate));
                } else {
                    fused.push(sample(&mut candidate));
                    original.push(sample(&mut baseline));
                }
                if let Some(tuned) = &mut tuned {
                    tuned_ms.push(sample(tuned));
                }
            }
            original.sort_by(f64::total_cmp);
            fused.sort_by(f64::total_cmp);
            tuned_ms.sort_by(f64::total_cmp);
            println!(
                "{device} {workload:?} {} selected={selected} decoded_bytes={decoded_bytes} \
                peak_plan_bytes={:?}/{:?} unfused_ms={original:?} candidate_ms={fused:?} tuned_ms={tuned_ms:?}",
                format.name(),
                baseline
                    .activation_memory_plan_stats()
                    .map(|s| s.peak_bytes),
                candidate
                    .activation_memory_plan_stats()
                    .map(|s| s.peak_bytes)
            );
        }
    }
}

#[test]
#[ignore = "release performance probe; hold the shared host lock"]
#[allow(clippy::assertions_on_constants)]
fn packed_fusion_cpu_release_ab() {
    // Keep the ignored benchmark debug-compilable while rejecting debug runs.
    // A const assertion would fail every debug all-target check before selection.
    assert!(!cfg!(debug_assertions), "use a release build");
    measure("cpu", cpu);
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "release performance probe; hold the shared host lock"]
#[allow(clippy::assertions_on_constants)]
fn packed_fusion_cuda_release_ab() {
    use nxrt_ep_cuda::CudaExecutionProvider;
    assert!(!cfg!(debug_assertions), "use a release build");
    measure("cuda", |policy| {
        Arc::new(
            CudaExecutionProvider::initialized(0)
                .unwrap()
                .with_ablation(policy),
        )
    });
}

fn cpu(policy: Ablation) -> Arc<dyn ExecutionProvider> {
    Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_ablation(policy),
    )
}

#[test]
fn packed_policy_is_instance_local() {
    for (workload, policy, fused) in [
        (
            Workload::MatMul(1),
            Ablation::default().without([Fusion::AffineMatMul]),
            "BlockQuantizedMatMul",
        ),
        (
            Workload::Gather,
            Ablation::default().without([Fusion::AffineMatMul, Fusion::PackedGather]),
            "DequantizePackedGather",
        ),
        (
            Workload::Grouped { repeated: false },
            Ablation::ALL,
            "PackedGroupedMatMul",
        ),
    ] {
        let (g, inputs, _) = fixture(workload, Format::Q8_0, 64, 256);
        let (mut a, mut b) = ablation::pair(g, &cpu, policy, "DequantizePacked", fused, true);
        let inputs: Vec<_> = inputs
            .iter()
            .map(|(name, tensor)| (*name, tensor))
            .collect();
        let expected = a.run(&inputs).unwrap()[0].to_vec_f32();
        let result = b.run(&inputs).unwrap()[0].to_vec_f32();
        assert!(!expected.is_empty());
        assert_eq!(result.len(), expected.len());
        assert!(
            expected
                .iter()
                .zip(result)
                .all(|(x, y)| (x - y).abs() <= 1e-4 * x.abs().max(1.0))
        );
    }
}
