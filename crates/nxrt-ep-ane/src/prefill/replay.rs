//! Use the real pass registry, then throw away the producer and its policy.
//! A one-row input keeps execution on Host even on a machine with an ANE.
use super::*;
use crate::fusion::Rules;
use nxrt_ir::{NodeId, TensorData, WeightRef, graph_rewrite::PassContext, static_shape};
use nxrt_optimizer::ablation::Ablation;
use nxrt_session::{InferenceSession, Tensor};

pub(super) fn provider(profile: Profile, policy: Ablation) -> Arc<MixedPrecisionProvider> {
    Arc::new(
        MixedPrecisionProvider::from_host(
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
            profile,
            false,
        )
        .with_ablation(policy),
    )
}

pub(super) fn reopen(profile: Profile) -> Arc<MixedPrecisionProvider> {
    provider(
        profile,
        Ablation::default().without_exact([
            Rules::AneFusePackedProjectionBoundaries,
            Rules::AneFuseActivatedProjectionPair,
        ]),
    )
}

fn source(op: &str) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 23);
    g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let shape = || static_shape([1, 32]);
    let x = g.create_named_value("x", DataType::Float32, shape());
    g.add_input(x);
    let normalized = !matches!(op, residual::LINEAR | residual::OP);
    let input = if normalized {
        let scale = g.create_named_value("scale", DataType::Float32, static_shape([32]));
        let scales = std::array::from_fn::<_, 32, _>(|i| 0.5f32 + i as f32 / 32.);
        g.set_initializer(
            scale,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![32],
                bytemuck::cast_slice(&scales).to_vec(),
            ))),
        );
        let v = g.create_named_value("normalized", DataType::Float32, shape());
        g.insert_node(Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(scale)],
            vec![v],
        ));
        v
    } else {
        x
    };
    // Q4_0 identity, with a negative diagonal in the second output bank.
    let mut bank = |name, negative| {
        let w = g.create_named_value(name, DataType::Uint8, static_shape([32, 1, 18]));
        let mut bytes = vec![0x88u8; 32 * 18];
        for (i, b) in bytes.chunks_exact_mut(18).enumerate() {
            b[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            let nibble = if i < 16 { 1 } else { 16 };
            if negative {
                b[2 + i % 16] -= nibble;
            } else {
                b[2 + i % 16] += nibble;
            }
        }
        g.set_initializer(
            w,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![32, 1, 18],
                bytes,
            ))),
        );
        Some(w)
    };
    let w = bank("w", false);
    let second = (op == norm::MULTI).then(|| bank("second", true)).flatten();
    let mid = g.create_named_value("first", DataType::Float32, shape());
    let mut outputs = vec![mid];
    let (kind, inputs) = match op {
        norm::MULTI => {
            outputs.push(g.create_named_value("other", DataType::Float32, shape()));
            (multi::OP, vec![Some(input), w, None, second])
        }
        residual::LINEAR | norm::LINEAR => ("BlockQuantizedMatMul", vec![Some(input), w]),
        _ => ("BlockQuantizedSwiGLU", vec![Some(input), w, w, w]),
    };
    let mut node =
        Node::new(NodeId(0), kind, inputs, outputs.clone()).with_domain(nxrt_ir::RUNTIME_DOMAIN);
    node.attributes.insert("K".into(), Attribute::Int(32));
    let format = b"gguf:q4_0".to_vec();
    if op == norm::MULTI {
        node.attributes
            .insert("ns".into(), Attribute::Ints(vec![32, 32]));
        node.attributes
            .insert("formats".into(), Attribute::Strings(vec![format; 2]));
    } else {
        node.attributes.insert("N".into(), Attribute::Int(32));
        if kind == "BlockQuantizedMatMul" {
            node.attributes
                .insert("format".into(), Attribute::String(format));
        } else {
            node.attributes.insert("N_ff".into(), Attribute::Int(32));
            node.attributes
                .insert("formats".into(), Attribute::Strings(vec![format; 3]));
        }
    }
    g.insert_node(node);
    if matches!(op, residual::LINEAR | residual::OP | norm::OP) {
        let y = g.create_named_value("sum", DataType::Float32, shape());
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(mid)],
            vec![y],
        ));
        outputs[0] = y;
    }
    for out in outputs {
        g.add_output(out);
    }
    g
}

fn encode(op: &str, profile: Profile, enabled: bool) -> Vec<u8> {
    let mut g = source(op);
    let rule = Rules::AneFusePackedProjectionBoundaries;
    let mut policy = Ablation::default().observed();
    if !enabled {
        policy = policy.without_exact([rule.clone()]);
    }
    let producer = provider(profile, policy.clone());
    for pass in producer
        .custom_passes()
        .into_iter()
        .filter(|p| p.name() == "FusePackedProjectionBoundaries")
    {
        pass.run(&mut g, &PassContext::new()).unwrap();
    }
    let counts = &policy.snapshot()[&rule];
    assert_eq!(
        (counts.changed, counts.skipped),
        if enabled { (1, 0) } else { (0, 1) },
        "{op}"
    );
    nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap()
}

fn check_ports(g: &mut Graph, profile: Profile, op: &str) {
    assert_eq!(g.num_nodes(), 1, "{op}");
    let id = g.value(g.outputs()[0]).producer().unwrap();
    let n = g.node(id);
    assert_eq!(n.op_type, op);
    assert!(profile.candidate(g, n), "{op}");
    let mut shapes = n
        .inputs()
        .iter()
        .map(|&slot| {
            slot.map(|v| nxrt_ir::as_static_shape(g.value(v).shape()).unwrap())
                .unwrap_or_default()
        })
        .collect::<Vec<_>>();
    let provider = reopen(profile);
    let bind = |shapes: &[Vec<usize>], revision| {
        provider.get_graph_kernel(
            ep::GraphKernelRequest {
                graph: g,
                node: n,
                inputs: n.inputs(),
                scope: Default::default(),
                execution_resources: None,
                initializer_resolver: None,
            },
            shapes,
            revision,
        )
    };
    let rejected = |shapes: &[Vec<usize>], revision| {
        assert!(
            bind(shapes, revision).is_err_and(|e| e
                .to_string()
                .contains("invalid ANE projection boundary bindings")),
            "{op}"
        );
    };
    rejected(&shapes, 2);
    for (i, slot) in n.inputs().iter().enumerate() {
        if slot.is_some() {
            shapes[i][0] += 1;
            rejected(&shapes, 1);
            shapes[i][0] -= 1;
        }
    }
    let mut bad = n.clone();
    bad.attributes.insert(
        if op == norm::MULTI {
            heads::HEADS
        } else {
            output_heads::ATTR
        }
        .into(),
        Attribute::Int(1),
    );
    assert!(!profile.candidate(g, &bad));
    let ports = n
        .input_values()
        .chain(n.output_values())
        .collect::<Vec<_>>();
    for v in ports {
        let original = g.value(v).layout.clone();
        let rank = g.value(v).shape().len();
        g.value_mut(v)
            .set_layout(TensorLayout::strided(vec![0; rank.max(1)]));
        assert!(!profile.candidate(g, g.node(id)), "{op} {v:?}");
        g.value_mut(v).set_layout(original);
    }
    assert!(profile.candidate(g, g.node(id)));
}

#[test]
fn every_projection_boundary_reopens_with_rewrites_disabled() {
    compare(false);
}

#[test]
#[ignore = "release Host timing, run under the shared benchmark queue"]
fn time_projection_boundaries() {
    compare(true);
}

fn compare(timing: bool) {
    let profile = Profile {
        linear_prefill: true,
        min_rows: std::num::NonZeroUsize::new(2).unwrap(),
        host_gflops: 0.1,
        host_multi_gflops: 0.1,
        ..super::tests::profile()
    };
    let data = std::array::from_fn::<_, 32, _>(|i| (i as f32 - 15.) / 16.);
    let x = Tensor::from_f32(&[1, 32], &data).unwrap();

    for op in [
        residual::LINEAR,
        residual::OP,
        norm::LINEAR,
        norm::SWIGLU,
        norm::OP,
        norm::MULTI,
    ] {
        let mut arms = [false, true].map(|enabled| {
            let bytes = encode(op, profile, enabled);
            let mut g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
            if enabled {
                check_ports(&mut g, profile, op);
            } else {
                assert!(g.num_nodes() > 1);
            }
            let provider = reopen(profile);
            let session = InferenceSession::builder()
                .model_graph(g, Arc::new(nxrt_loader::WeightStore::new()))
                .execution_provider(provider.clone())
                .build()
                .unwrap();
            assert_eq!(session.graph().num_nodes() == 1, enabled, "{op}");
            (session, provider)
        });
        let [control, fused] = arms.each_mut().map(|(session, provider)| {
            let values = session
                .run(&[("x", &x)])
                .unwrap()
                .iter()
                .map(|v| v.to_vec_f32())
                .collect::<Vec<_>>();
            assert_eq!(provider.counters().snapshot().1, 0);
            values
        });
        assert_eq!(control.len(), if op == norm::MULTI { 2 } else { 1 });
        assert_eq!(control.len(), fused.len());
        for (a, b) in control.iter().zip(&fused) {
            assert_eq!(a.len(), 32);
            assert!(a.iter().any(|v| v.abs() > 0.1));
            assert_eq!(a.len(), b.len());
            for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                assert!((x - y).abs() <= 1e-6, "{op} output[{i}]: {x} vs {y}");
            }
        }
        if timing {
            measure(op, &mut arms, &x);
        }
    }
}

fn measure(op: &str, arms: &mut [(InferenceSession, Arc<MixedPrecisionProvider>); 2], x: &Tensor) {
    const RUNS: usize = 256;
    let mut elapsed = [Vec::new(), Vec::new()];
    for round in 0..=8 {
        for arm in [0, 1, 1, 0] {
            let (session, provider) = &mut arms[arm];
            let start = std::time::Instant::now();
            for _ in 0..RUNS {
                std::hint::black_box(session.run(&[("x", x)]).unwrap());
            }
            let ns = start.elapsed().as_nanos() / RUNS as u128;
            assert_eq!(provider.counters().snapshot().1, 0);
            if round > 0 {
                elapsed[arm].push(ns);
            }
        }
    }
    let [off, on] = elapsed.map(|mut times| {
        times.sort_unstable();
        (times[7] + times[8]) / 2
    });
    println!("{op} single-row Host median ns off={off} on={on}");
}
