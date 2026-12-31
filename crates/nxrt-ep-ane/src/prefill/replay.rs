//! Use the real pass registry, then throw away the producer and its policy.
//! One-row controls stay on Host. Full tiles must report actual ANE work.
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

fn source(op: &str, rows: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 23);
    g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let shape = || static_shape([rows, 32]);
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
    // A distinct up bank makes a gate/up swap observable after reload.
    let second = if matches!(op, residual::LINEAR | norm::LINEAR) {
        None
    } else {
        bank("second", true)
    };
    let mid = g.create_named_value("first", DataType::Float32, shape());
    let mut outputs = vec![mid];
    let (kind, inputs) = match op {
        norm::MULTI => {
            outputs.push(g.create_named_value("other", DataType::Float32, shape()));
            (multi::OP, vec![Some(input), w, None, second])
        }
        residual::LINEAR | norm::LINEAR => ("BlockQuantizedMatMul", vec![Some(input), w]),
        _ => ("BlockQuantizedSwiGLU", vec![Some(input), w, second, w]),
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

fn encode(op: &str, profile: Profile, enabled: bool, rows: usize) -> Vec<u8> {
    let mut g = source(op, rows);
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
    compare(1, false);
}

#[test]
#[ignore = "release Host timing, run under the shared benchmark queue"]
fn time_projection_boundaries() {
    compare(1, true);
}

#[test]
#[ignore = "requires Apple Neural Engine"]
fn full_tile_projection_boundaries_execute_on_ane() -> Result<()> {
    crate::engine_count()?;
    compare(profile().tile_rows.get(), false);
    Ok(())
}

// Evaluate the diagonal banks algebraically, without calling either EP.
// Gate and down are I, up is -I. The two multi outputs are I and -I.
fn check_projection(op: &str, data: &[f32], outputs: &[Vec<f32>], tolerance: f64) {
    assert_eq!(outputs.len(), if op == norm::MULTI { 2 } else { 1 });
    for (port, output) in outputs.iter().enumerate() {
        assert_eq!(output.len(), data.len());
        for (row, x) in data.chunks_exact(32).enumerate() {
            let rms = (x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / 32.0 + 1e-5).sqrt();
            for (col, &value) in x.iter().enumerate() {
                let raw = f64::from(value);
                let v = if matches!(op, residual::LINEAR | residual::OP) {
                    raw
                } else {
                    raw * (0.5 + col as f64 / 32.) / rms
                };
                let expected = match op {
                    residual::LINEAR => v + raw,
                    norm::LINEAR => v,
                    norm::MULTI => {
                        if port == 0 {
                            v
                        } else {
                            -v
                        }
                    }
                    residual::OP | norm::OP | norm::SWIGLU => {
                        let product = -v * v / (1. + (-v).exp());
                        if op == norm::SWIGLU {
                            product
                        } else {
                            raw + product
                        }
                    }
                    _ => unreachable!(),
                };
                let actual = output[row * 32 + col];
                assert!(
                    (f64::from(actual) - expected).abs() <= tolerance,
                    "{op} port {port} [{row},{col}] {actual} vs {expected}"
                );
            }
        }
    }
}

const BOUNDARIES: [&str; 6] = [
    residual::LINEAR,
    residual::OP,
    norm::LINEAR,
    norm::SWIGLU,
    norm::OP,
    norm::MULTI,
];

fn profile() -> Profile {
    Profile {
        linear_prefill: true,
        min_rows: std::num::NonZeroUsize::new(2).unwrap(),
        host_gflops: 0.1,
        host_multi_gflops: 0.1,
        ..super::tests::profile()
    }
}

// Exercise full-tile eligibility in ordinary CI without constructing a device.
#[test]
fn full_tile_replay_preserves_one_accelerated_region_per_arm() {
    let profile = profile();
    for op in BOUNDARIES {
        for enabled in [false, true] {
            let bytes = encode(op, profile, enabled, profile.tile_rows.get());
            let g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
            let regions = profile.estimate_regions(&g, profile.tile_rows).unwrap();
            assert_eq!(regions.len(), 1, "{op} enabled={enabled}");
            let offer = &regions[0];
            assert!(offer.prefill_saved_us > 0. && offer.decode_saved_us == 0.);
            let banks = match op {
                norm::LINEAR | residual::LINEAR => 1,
                norm::MULTI => 2,
                _ => 3,
            };
            assert_eq!(offer.weight_bytes.get(), banks * 32 * 32 * 2, "{op}");
            let selected = g.node(offer.node);
            assert_eq!(residual::is_boundary(selected), enabled);
            if enabled {
                assert_eq!(selected.op_type, op);
            }
        }
    }
}

fn compare(rows: usize, timing: bool) {
    let profile = profile();
    let data: Vec<_> = (0..rows * 32)
        .map(|i| (((i + i / 32 * 3) % 32) as f32 - 15.) / 16.)
        .collect();
    let changed: Vec<_> = data.iter().map(|v| 0.25 - v * 0.75).collect();
    let x = Tensor::from_f32(&[rows, 32], &data).unwrap();
    let second = Tensor::from_f32(&[rows, 32], &changed).unwrap();

    for op in BOUNDARIES {
        let mut arms = [false, true].map(|enabled| {
            let bytes = encode(op, profile, enabled, rows);
            let mut g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
            drop(bytes);
            if enabled {
                check_ports(&mut g, profile, op);
            } else {
                assert!(g.num_nodes() > 1);
            }
            let signature = |graph: &Graph| {
                let mut ops = graph
                    .nodes()
                    .values()
                    .map(|n| (n.domain().to_owned(), n.op_type.clone()))
                    .collect::<Vec<_>>();
                ops.sort_unstable();
                ops
            };
            let expected = signature(&g);
            let provider = reopen(profile);
            let session = InferenceSession::builder()
                .model_graph(g, Arc::new(nxrt_loader::WeightStore::new()))
                .execution_provider(provider.clone())
                .build()
                .unwrap();
            let graph = session
                .whole_native_graph()
                .expect("one prepared projection region");
            assert_eq!(signature(graph), expected, "{op} enabled={enabled}");
            (session, provider)
        });
        let tolerance = if rows == 1 { 1e-6 } else { 0.01 };
        for (run, (input, values)) in [(&x, &data), (&second, &changed)].into_iter().enumerate() {
            let [control, fused] = arms.each_mut().map(|(session, provider)| {
                let before = provider.counters().snapshot();
                let outputs = session
                    .run(&[("x", input)])
                    .unwrap()
                    .iter()
                    .map(|v| v.to_vec_f32())
                    .collect::<Vec<_>>();
                let after = provider.counters().snapshot();
                if rows == 1 {
                    assert_eq!(after, (0, 0, 0), "{op}");
                } else {
                    if run > 0 {
                        assert_eq!(after.0, before.0, "{op} recompiled on an input change");
                    }
                    assert!(after.1 > before.1, "{op} did not dispatch on ANE");
                    assert_eq!(after.2 - before.2, rows, "{op}");
                }
                check_projection(op, values, &outputs, tolerance);
                outputs
            });
            for (a, b) in control.iter().flatten().zip(fused.iter().flatten()) {
                assert!(f64::from((a - b).abs()) <= tolerance, "{op}: {a} vs {b}");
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
