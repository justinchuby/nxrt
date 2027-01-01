use std::ffi::OsString;
use std::sync::{Mutex, MutexGuard};

use nxrt_ir::{DataType, Graph, Node, ValueId, WeightRef};
use nxrt_session::{InferenceSession, Tensor};

const ENV_NAME: &str = "NXRT_PROJECTION_FUSION";
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct ProjectionFusionEnv {
    previous: Option<OsString>,
}

impl ProjectionFusionEnv {
    fn set(enabled: bool) -> Self {
        let previous = std::env::var_os(ENV_NAME);
        // SAFETY: every test in this integration-test process holds ENV_LOCK
        // while mutating or reading this process-global setting.
        unsafe {
            if enabled {
                std::env::set_var(ENV_NAME, "1");
            } else {
                std::env::remove_var(ENV_NAME);
            }
        }
        Self { previous }
    }
}

impl Drop for ProjectionFusionEnv {
    fn drop(&mut self) {
        // SAFETY: ProjectionFusionEnv is created and dropped while ENV_LOCK is
        // held, so no sibling test in this process can race this restoration.
        unsafe {
            if let Some(previous) = &self.previous {
                std::env::set_var(ENV_NAME, previous);
            } else {
                std::env::remove_var(ENV_NAME);
            }
        }
    }
}

fn env_lock() -> MutexGuard<'static, ()> {
    ENV_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// Keep the external opset-21 ingress and serialization path without invoking
// a Python environment to build the same six small models at test time.
fn model_bytes(scenario: &str) -> Vec<u8> {
    use nxrt_ir::{Attribute, NodeId, TensorData, static_shape};

    fn initializer(
        g: &mut Graph,
        name: &str,
        dtype: DataType,
        dims: &[usize],
        data: Vec<u8>,
    ) -> ValueId {
        let id = g.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        g.set_initializer(
            id,
            WeightRef::Inline(TensorData::from_raw(dtype, dims.to_vec(), data).into()),
        );
        id
    }

    fn op(g: &mut Graph, name: &str, kind: &str, inputs: &[ValueId]) -> ValueId {
        let out = g.create_named_value(name, DataType::Float32, static_shape([1, 2]));
        let mut node = Node::new(
            NodeId(0),
            kind,
            inputs.iter().copied().map(Some).collect(),
            vec![out],
        );
        if matches!(kind, "MatMulNBits" | "Silu") {
            node.set_domain("com.microsoft");
        }
        if kind == "MatMulNBits" {
            for (key, value) in [
                ("K", 32),
                ("N", 2),
                ("bits", 4),
                ("block_size", 32),
                ("accuracy_level", 4),
            ] {
                node.attributes.insert(key.into(), Attribute::Int(value));
            }
        }
        g.insert_node(node);
        out
    }

    let mut g = Graph::new();
    g.set_opset_import("", 21);
    g.set_opset_import("com.microsoft", 1);
    let dynamic = scenario == "filtered_bias";
    let rows = if dynamic { 3 } else { 1 };
    let x = g.create_named_value("X", DataType::Float32, static_shape([rows, 32]));
    g.add_input(x);
    let x = if dynamic {
        let mask = g.create_named_value("mask", DataType::Bool, static_shape([rows]));
        g.add_input(mask);
        let extent = g.create_symbol(Some("selected_rows".into()));
        let filtered = g.create_named_value(
            "selected",
            DataType::Float32,
            vec![nxrt_ir::Dim::Symbolic(extent), nxrt_ir::Dim::Static(32)],
        );
        let mut node = Node::new(
            NodeId(0),
            "Compress",
            vec![Some(x), Some(mask)],
            vec![filtered],
        );
        node.attributes.insert("axis".into(), Attribute::Int(0));
        g.insert_node(node);
        filtered
    } else {
        x
    };
    let floats = |values: [f32; 2]| {
        values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    };
    let mut projection = |name: &str, offset: u8, scales| {
        // Two rows of 32 consecutive 4-bit codes, low nibble first.
        let code = |i: u8| (3 * i + offset) & 15;
        let packed = (0..64)
            .step_by(2)
            .map(|i| code(i) | (code(i + 1) << 4))
            .collect();
        let weights = initializer(
            &mut g,
            &format!("{name}_B"),
            DataType::Uint8,
            &[2, 1, 16],
            packed,
        );
        let scale = initializer(
            &mut g,
            &format!("{name}_scales"),
            DataType::Float32,
            &[2, 1],
            floats(scales),
        );
        let mut inputs = vec![x, weights, scale];
        if scenario == "zero_point" {
            inputs.push(initializer(
                &mut g,
                &format!("{name}_zp"),
                DataType::Uint8,
                &[2, 1],
                vec![0x88; 2],
            ));
        }
        op(&mut g, &format!("{name}_raw"), "MatMulNBits", &inputs)
    };
    let gate = projection("gate", 1, [0.25, 0.125]);
    let up = (!dynamic).then(|| projection("up", 5, [0.5, 0.375]));
    let input = if matches!(scenario, "bias" | "exposed_bias" | "filtered_bias") {
        let bias = initializer(
            &mut g,
            "gate_bias",
            DataType::Float32,
            &[2],
            floats([0.1, -0.2]),
        );
        op(&mut g, "gate_biased", "Add", &[gate, bias])
    } else {
        gate
    };
    let Some(up) = up else {
        let mut shape = g.value(x).shape().to_vec();
        shape[1] = nxrt_ir::Dim::Static(2);
        g.value_mut(gate).set_shape(shape.clone());
        g.value_mut(input).set_shape(shape.clone());
        let output = op(&mut g, "Y", "Neg", &[input]);
        g.value_mut(output).set_shape(shape);
        g.add_output(output);
        return nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap();
    };
    let activation = if scenario == "decomposed" {
        let sigmoid = op(&mut g, "gate_sigmoid", "Sigmoid", &[input]);
        op(&mut g, "gate_activated", "Mul", &[input, sigmoid])
    } else {
        op(&mut g, "gate_activated", "Silu", &[input])
    };
    let output = op(&mut g, "Y", "Mul", &[activation, up]);
    g.add_output(output);
    match scenario {
        "escape" | "exposed_bias" => g.add_output(gate),
        "extra_consumer" => {
            let copy = op(&mut g, "gate_external_consumer", "Identity", &[gate]);
            g.add_output(copy);
        }
        "valid" | "bias" | "zero_point" | "decomposed" => (),
        _ => panic!("unknown projection fixture {scenario}"),
    }
    nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap()
}

fn build(bytes: &[u8], enabled: bool) -> InferenceSession {
    let _env = ProjectionFusionEnv::set(enabled);
    InferenceSession::builder()
        .model_bytes(bytes.to_vec())
        .build()
        .expect("build projection-fusion session")
}

fn count(graph: &Graph, op_type: &str) -> usize {
    graph
        .nodes()
        .values()
        .filter(|node| node.op_type == op_type)
        .count()
}

fn producer<'a>(graph: &'a Graph, value: ValueId, expected: &str) -> &'a Node {
    let node = graph.node(graph.value(value).producer().expect("produced value"));
    assert_eq!(node.op_type, expected);
    node
}

// Projection fusion is independent of CPU's lowering of the activation to SwiGLU.
fn separate_projections(graph: &Graph) -> ValueId {
    let activation = producer(graph, graph.outputs()[0], "SwiGLU");
    let [Some(gate), Some(up)] = activation.inputs() else {
        panic!("SwiGLU must consume gate and up");
    };
    assert_ne!(gate, up);
    for value in [*gate, *up] {
        producer(graph, value, "MatMulNBits");
    }
    assert_eq!(count(graph, "MatMulNBits"), 2);
    assert_eq!(count(graph, "Split"), 0);
    *gate
}

fn random_input() -> Tensor {
    let mut state = 0x5EED_1234u32;
    let values = (0..32)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
        })
        .collect::<Vec<_>>();
    Tensor::from_f32(&[1, 32], &values).unwrap()
}

fn initializer_bytes_by_name(bytes: &[u8], name: &str) -> Vec<u8> {
    let (graph, weights) = nxrt_loader::load_model_bytes_with_weights(
        bytes,
        ".",
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let (value, weight) = graph
        .initializers()
        .iter()
        .find(|(value, _)| graph.value(**value).name.as_deref() == Some(name))
        .expect("named initializer");
    let _ = value;
    weights.bytes(weight).unwrap().to_vec()
}

#[test]
fn projection_fusion_matches_unfused_and_concatenates_rows() {
    let _lock = env_lock();
    let bytes = model_bytes("valid");
    let input = random_input();

    let mut reference = build(&bytes, false);
    let expected = reference.run(&[("X", &input)]).unwrap();

    let mut fused = build(&bytes, true);
    assert_eq!(count(fused.graph(), "MatMulNBits"), 1);
    assert_eq!(count(fused.graph(), "Split"), 1);

    let fused_matmul = fused
        .graph()
        .nodes()
        .values()
        .find(|node| node.op_type == "MatMulNBits")
        .unwrap();
    assert_eq!(fused_matmul.domain(), nxrt_ir::RUNTIME_DOMAIN);
    assert_eq!(
        fused_matmul
            .attr("accuracy_level")
            .and_then(nxrt_ir::Attribute::as_int),
        Some(4)
    );
    let fused_weight = fused_matmul.inputs()[1].unwrap();
    let fused_scales = fused_matmul.inputs()[2].unwrap();
    let WeightRef::Inline(fused_weight_data) =
        fused.graph().initializers().get(&fused_weight).unwrap()
    else {
        panic!("fused weight must be materialized inline");
    };
    let WeightRef::Inline(fused_scale_data) =
        fused.graph().initializers().get(&fused_scales).unwrap()
    else {
        panic!("fused scales must be materialized inline");
    };
    assert_eq!(fused_weight_data.dims, vec![4, 1, 16]);
    assert_eq!(fused_scale_data.dims, vec![4, 1]);
    for old_name in ["gate_B", "up_B", "gate_scales", "up_scales"] {
        assert!(
            !fused.graph().initializers().keys().any(|value| fused
                .graph()
                .value(*value)
                .name
                .as_deref()
                == Some(old_name)),
            "orphaned initializer {old_name} must be removed"
        );
    }

    let mut expected_weight = initializer_bytes_by_name(&bytes, "gate_B");
    expected_weight.extend(initializer_bytes_by_name(&bytes, "up_B"));
    assert_eq!(fused_weight_data.data.as_slice(), expected_weight);
    let mut expected_scales = initializer_bytes_by_name(&bytes, "gate_scales");
    expected_scales.extend(initializer_bytes_by_name(&bytes, "up_scales"));
    assert_eq!(fused_scale_data.data.as_slice(), expected_scales);

    let actual = fused.run(&[("X", &input)]).unwrap();
    assert_eq!(actual[0].to_vec_f32(), expected[0].to_vec_f32());
}

#[test]
fn projection_fusion_runs_after_silu_rewrite() {
    let _lock = env_lock();
    let bytes = model_bytes("decomposed");
    let session = build(&bytes, true);
    assert_eq!(count(session.graph(), "Sigmoid"), 0);
    let graph = session.graph();
    let activation = producer(graph, graph.outputs()[0], "SwiGLU");
    let split = producer(graph, activation.inputs()[0].unwrap(), "Split");
    assert_eq!(activation.inputs(), split.outputs());
    producer(graph, split.inputs()[0].unwrap(), "MatMulNBits");
    assert_eq!(graph.num_nodes(), 3);
    assert_eq!(count(session.graph(), "MatMulNBits"), 1);
    assert_eq!(count(session.graph(), "Split"), 1);
}

#[test]
fn projection_fusion_flag_off_keeps_both_projections() {
    let _lock = env_lock();
    let session = build(&model_bytes("valid"), false);
    assert_eq!(session.graph().num_nodes(), 3);
    separate_projections(session.graph());
}

#[test]
fn projection_fusion_skips_bias_zero_point_and_escaping_outputs() {
    let _lock = env_lock();
    for scenario in ["bias", "zero_point", "escape"] {
        let bytes = model_bytes(scenario);
        let mut session = build(&bytes, true);
        // The two projections stay separate. A private Add may still be
        // absorbed independently into the gate's post-store epilogue.
        let biased = usize::from(scenario == "bias");
        assert_eq!(count(session.graph(), "MatMulNBits"), 2 - biased);
        assert_eq!(count(session.graph(), "MatMulNBitsBias"), biased);
        if scenario == "bias" {
            let mut reference = build(&model_bytes("exposed_bias"), false);
            assert_eq!(count(reference.graph(), "Add"), 1);
            assert_eq!(count(reference.graph(), "MatMulNBits"), 2);
            let x = random_input();
            let expected = reference.run(&[("X", &x)]).unwrap();
            let actual = session.run(&[("X", &x)]).unwrap();
            assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
        }
        assert_eq!(
            count(session.graph(), "Split"),
            0,
            "{scenario} must not split"
        );
    }
}

#[test]
fn projection_fusion_skips_projection_with_external_consumer() {
    let _lock = env_lock();
    let session = build(&model_bytes("extra_consumer"), true);
    let graph = session.graph();
    assert_eq!(graph.num_nodes(), 4);
    let gate = separate_projections(graph);
    let external = producer(graph, graph.outputs()[1], "Identity");
    assert_eq!(external.inputs(), &[Some(gate)]);
}

#[test]
fn projection_fusion_materializes_int64_split_initializer() {
    let _lock = env_lock();
    let bytes = model_bytes("valid");
    let session = build(&bytes, true);
    let split = session
        .graph()
        .nodes()
        .values()
        .find(|node| node.op_type == "Split")
        .unwrap();
    let split_value = split.inputs()[1].expect("explicit Split sizes input");
    assert_eq!(session.graph().value(split_value).dtype(), DataType::Int64);
    let WeightRef::Inline(split_data) = session.graph().initializers().get(&split_value).unwrap()
    else {
        panic!("split sizes must be an inline initializer");
    };
    assert_eq!(split_data.dims, vec![2]);
    let sizes = split_data
        .data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| i64::from_le_bytes(*bytes))
        .collect::<Vec<_>>();
    assert_eq!(sizes, vec![2, 2]);
}

#[test]
fn biased_projection_resolves_filtered_rows_on_each_run() {
    let _lock = env_lock();
    let mut session = build(&model_bytes("filtered_bias"), true);
    assert_eq!(count(session.graph(), "MatMulNBitsBias"), 1);
    let x = Tensor::from_f32(&[3, 32], &[0.; 96]).unwrap();
    for (mask, rows) in [([1, 0, 1], 2), ([0, 1, 0], 1), ([1, 1, 1], 3)] {
        let mask = Tensor::from_raw(DataType::Bool, vec![3], &mask).unwrap();
        let output = session.run(&[("X", &x), ("mask", &mask)]).unwrap();
        let expected = Tensor::from_f32(&[rows, 2], &[-0.1, 0.2].repeat(rows)).unwrap();
        assert_eq!(output[0].shape, [rows, 2]);
        assert_eq!(output[0].as_bytes(), expected.as_bytes());
    }
}
