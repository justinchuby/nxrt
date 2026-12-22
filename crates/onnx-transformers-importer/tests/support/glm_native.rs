use super::{
    Admission, LAYERS, assert_original, check_trace, config, fuse_source_projections, hf_key,
    hf_tensors_with_keys, import, oracle, reject, write_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

#[test]
fn glm_profiles_preserve_rotary_prefix_qkv_biases_and_sandwich_norms() {
    for (sandwich, biased) in [(false, true), (true, true), (false, false)] {
        let root = tempfile::tempdir().unwrap();
        let mut reference = oracle::glm(sandwich, biased);
        let sharded = biased;
        let dtype = if sharded { "BF16" } else { "F32" };
        let mut tensors = hf_tensors_with_keys(&reference, false, dtype, |key| {
            let name = hf_key(key);
            if key.ends_with(".post_attention_norm.weight") {
                name.replace(".post_attention_layernorm.", ".post_self_attn_layernorm.")
            } else if key.ends_with(".post_ffw_norm.weight") {
                name.replace(".post_feedforward_layernorm.", ".post_mlp_layernorm.")
            } else {
                name
            }
        });
        for layer in 0..LAYERS {
            fuse_source_projections(
                &mut tensors,
                layer,
                &["mlp.gate_proj", "mlp.up_proj"],
                "mlp.gate_up_proj",
            );
        }
        if sharded {
            for values in reference.weights.values_mut() {
                values
                    .iter_mut()
                    .for_each(|v| *v = half::bf16::from_f32(*v).to_f32());
            }
        }
        let mut cfg = config();
        cfg["hidden_size"] = json!(reference.hidden);
        cfg["intermediate_size"] = json!(2 * reference.hidden);
        cfg["head_dim"] = json!(reference.head_dims[0]);
        cfg["num_attention_heads"] = json!(reference.hidden / reference.head_dims[0]);
        cfg["torch_dtype"] = json!(if sharded { "bfloat16" } else { "float32" });
        if sandwich {
            cfg["model_type"] = json!("glm4");
            cfg["architectures"] = json!(["Glm4ForCausalLM"]);
            cfg["partial_rotary_factor"] = json!(0.5);
            cfg["attention_bias"] = json!(biased);
        } else {
            cfg["model_type"] = json!("glm");
            cfg["architectures"] = json!(["GlmForCausalLM"]);
            if !biased {
                cfg["attention_bias"] = json!(false);
            }
        }
        let windows = write_checkpoint(root.path(), &cfg, &tensors, sharded);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if sharded { 2 } else { 1 },
            false,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|n| n.is_default_domain()));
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
        if sandwich {
            let missing = "model.layers.0.post_self_attn_layernorm.weight";
            tensors.retain(|t| t.name != missing);
            write_checkpoint(invalid.path(), &cfg, &tensors, false);
            reject(
                invalid.path(),
                &format!("missing checkpoint tensor {missing:?}"),
            );
        } else if biased {
            let mut output_bias = tensors
                .iter()
                .find(|t| t.name == "model.layers.0.self_attn.q_proj.bias")
                .unwrap()
                .clone();
            output_bias.name = "model.layers.0.self_attn.o_proj.bias".into();
            tensors.push(output_bias);
            write_checkpoint(invalid.path(), &cfg, &tensors, false);
            reject(invalid.path(), "model.layers.0.self_attn.o_proj.bias");
        }
    }
}
