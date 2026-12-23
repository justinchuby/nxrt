use super::{
    Admission, LAYERS, assert_original, check_trace, config, hf_key, hf_tensors_with_keys, import,
    llama3_reference_divisors, llama3_scaling, oracle, reject, write_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

#[test]
fn apertus_mapped_xielu_coefficients_match_scalar_native_feedback() {
    for scaled in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut reference = oracle::apertus();
        let mut cfg = config();
        cfg["model_type"] = json!("apertus");
        cfg["architectures"] = json!(["ApertusForCausalLM"]);
        cfg["hidden_act"] = json!("xielu");
        cfg["post_norm"] = json!(false);
        cfg["qk_norm"] = json!(true);
        cfg["hidden_dropout"] = json!(0.);
        if scaled {
            cfg.as_object_mut().unwrap().remove("torch_dtype");
            cfg["dtype"] = json!("bfloat16");
            cfg["max_position_embeddings"] = json!(1024);
            cfg["rope_scaling"] = llama3_scaling();
            cfg["rope_scaling"]["type"] = json!("llama3");
            reference.rotary_frequency_factors = Some(llama3_reference_divisors());
        }
        let dtype = if scaled { "BF16" } else { "F32" };
        let mut tensors = hf_tensors_with_keys(&reference, false, dtype, |key| {
            if let Some((stem, role)) = key.split_once(".ffn_act.") {
                let layer = stem.strip_prefix("blk.").unwrap();
                return format!("model.layers.{layer}.mlp.act_fn.{role}");
            }
            hf_key(key)
                .replace(".input_layernorm.", ".attention_layernorm.")
                .replace(".post_attention_layernorm.", ".feedforward_layernorm.")
        });
        if scaled {
            for values in reference.weights.values_mut() {
                values
                    .iter_mut()
                    .for_each(|v| *v = half::bf16::from_f32(*v).to_f32());
            }
        }
        let windows = write_checkpoint(root.path(), &cfg, &tensors, scaled);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if scaled { 2 } else { 1 },
            false,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|node| node.is_default_domain()));
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Expm1")
                .count(),
            LAYERS
        );
        for opt in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                opt,
                &reference,
                false,
            );
        }
        let invalid = tempfile::tempdir().unwrap();
        if scaled {
            let missing = "model.layers.0.mlp.act_fn.eps";
            tensors.retain(|t| t.name != missing);
            write_checkpoint(invalid.path(), &cfg, &tensors, false);
            reject(
                invalid.path(),
                &format!("missing checkpoint tensor {missing:?}"),
            );
        } else {
            cfg["post_norm"] = json!(true);
            write_checkpoint(invalid.path(), &cfg, &tensors, false);
            reject(
                invalid.path(),
                "requires pre-RMSNorm and per-head Q/K RMSNorm",
            );
        }
    }
}
