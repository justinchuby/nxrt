//! The system cache may retain code and constants, never the previous request.
use super::*;
use nxrt_ep_api::abi::PluginSessionOptions;
use nxrt_session::{
    SharedWeightGroup,
    state::{GraphStateBinding, StateDecision, StateExtent, TensorSlot, TensorStateSpec},
};
use std::{env, fs::OpenOptions, process::Command};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SHAPE: [usize; 4] = [1, 16, 1, 1];
const CHILD: &str = "NXRT_TEST_ANE_FEEDBACK_PHASE";
const CASE: &str = "cache::system_cache_reloads_graph_without_request_state";

fn build(
    group: &SharedWeightGroup,
    strict: bool,
    diagonal: &[f32; 16],
) -> Result<InferenceSession> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, h, z, next] = ["x", "prior", "projection", "next"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape(SHAPE)));
    graph.add_input(x);
    graph.add_input(h);
    graph.add_output(next);
    let shape = [16, 16, 1, 1];
    let weight = graph.create_named_value("filter", DataType::Float32, static_shape(shape));
    let mut matrix = [0f32; 256];
    for i in 0..16 {
        matrix[i * 17] = diagonal[i];
    }
    graph.set_initializer(
        weight,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            shape.to_vec(),
            bytemuck::cast_slice(&matrix).to_vec(),
        ))),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Conv",
        vec![Some(x), Some(weight)],
        vec![z],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(z), Some(h)],
        vec![next],
    ));
    let plugin = exclusive_ane(PluginSessionOptions::new([
        ("ep.ane.allow_fp16_compute".into(), "1".into()),
        (
            "ep.ane.require_cached_model".into(),
            u8::from(strict).to_string(),
        ),
    ])?)?;
    Ok(InferenceSession::builder()
        .weight_sharing_group(group)
        .model_graph(graph, Default::default())
        .execution_provider(plugin)
        .build()?)
}

fn child(phase: &str, nonce: u64) -> Result<()> {
    let group = SharedWeightGroup::new("ane-feedback");
    // Use fresh constants so the cold check never needs to purge shared cache entries.
    // All coefficients and expected results are exactly representable in FP16.
    let mut diagonal: [f32; 16] =
        std::array::from_fn(|i| (((nonce >> (4 * i)) & 15) + 1) as f32 / 16.);
    if phase == "changed" {
        diagonal[0] = -diagonal[0];
    }
    if matches!(phase, "cold" | "changed") {
        let error = build(&group, true, &diagonal)
            .err()
            .ok_or("unexpected hit on unseen weights")?;
        let reason = error.to_string();
        assert!(
            reason.contains("no cached ANE model")
                && reason.contains("ep.ane.require_cached_model=0"),
            "{reason}"
        );
        return Ok(());
    }
    let session = build(&group, phase != "warm", &diagonal)?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.graph().num_nodes(), 1);
    assert!(session.graph().nodes().values().all(is_plugin_fused_node));
    let spec = TensorStateSpec::new(
        &group,
        vec![TensorSlot {
            name: "history".into(),
            dtype: DataType::Float32,
            shape: SHAPE.map(StateExtent::Fixed).into(),
        }],
    )?;
    let mut step = session.bind_state(
        &spec,
        &[GraphStateBinding {
            slot: "history",
            input: "prior",
            output: "next",
        }],
    )?;
    let seed = match phase {
        "warm" => 8.,
        "replay" => -4.,
        "retry" => 0.,
        _ => return Err("unknown ANE phase".into()),
    };
    let head = spec.start(vec![("history", Tensor::from_f32(&SHAPE, &[seed; 16])?)])?;
    let base = head.pin()?;
    let sibling = base.fork();
    let input = |v| Tensor::from_f32(&SHAPE, &[v; 16]);
    let expected = |sum: f32| diagonal.map(|coefficient| seed + coefficient * sum);
    #[expect(
        clippy::result_large_err,
        reason = "the session fixes the decision callback's error type"
    )]
    let aborted = step.run_with_decision(
        head.reserve(base.version())?,
        &[("x", &input(6.)?)],
        |outputs| {
            assert_eq!(outputs[0].to_vec_f32(), expected(6.));
            Ok(StateDecision::Abort)
        },
    )?;
    assert!(aborted.is_none());
    assert_eq!(head.version()?, *base.version());
    for (branch, delta, sum) in [(&head, 2., 2.), (&sibling, -4., -4.), (&head, 6., 8.)] {
        let result = step.run(
            branch.reserve(&branch.version()?)?,
            &[("x", &input(delta)?)],
        )?;
        assert!(result.outputs.is_empty());
        assert_eq!(
            result.state.get().get("history").unwrap().to_vec_f32(),
            expected(sum)
        );
    }
    assert_eq!(base.get().get("history").unwrap().to_vec_f32(), [seed; 16]);
    Ok(())
}

#[test]
#[ignore = "requires an Apple Neural Engine, a persistent system compiler cache and NXRT_ANE_PLUGIN"]
fn system_cache_reloads_graph_without_request_state() -> Result<()> {
    if let Ok(request) = env::var(CHILD) {
        let (phase, nonce) = request.split_once('/').ok_or("expected phase/nonce")?;
        child(phase, nonce.parse()?)?;
        println!("verified ANE {phase}");
        return Ok(());
    }
    let lock = OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos() as u64;
    for phase in ["cold", "warm", "replay", "changed", "retry"] {
        let output = Command::new(env::current_exe()?)
            .args([
                "--ignored",
                "--exact",
                CASE,
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, format!("{phase}/{nonce}"))
            .env("NXRT_ORT_LIB", "/nonexistent/nxrt-no-ort")
            .output()?;
        let log = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success()
                && log.contains(&format!("verified ANE {phase}"))
                && log.contains("test result: ok. 1 passed"),
            "{phase}: {log}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        println!("verified ANE {phase}");
    }
    Ok(())
}
