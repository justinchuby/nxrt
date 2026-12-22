use super::{
    Admission, assert_original, check_trace, hf_tensors, import, oracle, qwen_config, reject,
    split_moe::split_tensors, write_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

#[test]
fn qwen2_moe_preserves_split_and_grouped_weights_with_independent_shared_gate() {
    let (width, shared_width) = (7, 5);
    for split in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let layers: &[_] = if split { &[0, 1] } else { &[1] };
        let mut fixture = oracle::qwen2_moe(layers, width, shared_width, !split);
        let mut cfg = qwen_config(false, false);
        cfg["model_type"] = json!("qwen2_moe");
        cfg["architectures"] = json!(["Qwen2MoeForCausalLM"]);
        cfg["num_experts"] = json!(3);
        cfg["num_experts_per_tok"] = json!(2);
        cfg["moe_intermediate_size"] = json!(width);
        cfg["shared_expert_intermediate_size"] = json!(shared_width);
        cfg["norm_topk_prob"] = json!(!split);
        cfg["decoder_sparse_step"] = json!(if split { 1 } else { 2 });
        let mut tensors = if split {
            cfg["torch_dtype"] = json!("bfloat16");
            let tensors = split_tensors(&fixture, width, true, false);
            for values in fixture.weights.values_mut() {
                values
                    .iter_mut()
                    .for_each(|v| *v = half::bf16::from_f32(*v).to_f32());
            }
            tensors
        } else {
            cfg["use_sliding_window"] = json!(true);
            cfg["sliding_window"] = json!(2);
            cfg["layer_types"] = json!(["full_attention", "sliding_attention"]);
            fixture.layer_windows = Some(vec![None, Some(2)]);
            hf_tensors(&fixture, false, "F32")
        };
        let windows = write_checkpoint(root.path(), &cfg, &tensors, split);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if split { 2 } else { 1 },
            false,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|node| node.is_default_domain()));
        let count = |op| graph.nodes().values().filter(|n| n.op_type == op).count();
        assert_eq!(count("TopK"), layers.len());
        assert_eq!(count("ScatterND"), if split { layers.len() } else { 0 });
        assert_eq!(
            count("GroupedMatMul"),
            if split { 0 } else { 2 * layers.len() }
        );
        for opt in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                opt,
                &fixture,
                false,
            );
        }
        if split {
            let invalid = tempfile::tempdir().unwrap();
            let missing = "model.layers.0.mlp.shared_expert_gate.weight";
            tensors.retain(|t| t.name != missing);
            write_checkpoint(invalid.path(), &cfg, &tensors, false);
            reject(
                invalid.path(),
                &format!("missing checkpoint tensor {missing:?}"),
            );
        }
    }
}
