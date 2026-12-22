use super::{
    Admission, CONTEXT, LAYERS, assert_original, check_trace, config, fixture, hf_tensors, import,
    reject, write_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

#[test]
fn phi3_fused_source_rows_match_full_and_sliding_native_feedback() {
    for window in [None, Some(2)] {
        let root = tempfile::tempdir().unwrap();
        let mut reference = fixture();
        reference.rotary_split_half = true;
        reference.rotary_layer_parameters = Some(vec![(250_000., 1.); LAYERS]);
        reference.attention_window = window;
        let sharded = window.is_none();
        let dtype = if sharded { "BF16" } else { "F32" };
        let mut tensors = hf_tensors(&reference, false, dtype);
        for layer in 0..LAYERS {
            let mut fuse = |roles: &[&str], target: &str| {
                let part = |role: &str| format!("model.layers.{layer}.{role}.weight");
                let mut constituents = roles.iter().map(|role| {
                    let name = part(role);
                    let index = tensors.iter().position(|t| t.name == name).unwrap();
                    tensors.swap_remove(index)
                });
                let mut fused = constituents.next().unwrap();
                for tensor in constituents {
                    assert_eq!(tensor.shape[1], fused.shape[1]);
                    fused.shape[0] += tensor.shape[0];
                    fused.bytes.extend(tensor.bytes);
                }
                fused.name = part(target);
                tensors.push(fused);
            };
            fuse(
                &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                "self_attn.qkv_proj",
            );
            fuse(&["mlp.gate_proj", "mlp.up_proj"], "mlp.gate_up_proj");
        }
        if sharded {
            for values in reference.weights.values_mut() {
                values
                    .iter_mut()
                    .for_each(|v| *v = half::bf16::from_f32(*v).to_f32());
            }
        }
        let mut cfg = config();
        cfg["model_type"] = json!("phi3");
        cfg["architectures"] = json!(["Phi3ForCausalLM"]);
        cfg["original_max_position_embeddings"] = json!(CONTEXT);
        cfg["attention_bias"] = json!(false);
        cfg["hidden_act"] = json!("silu");
        cfg["rope_theta"] = json!(250_000.);
        cfg["rope_scaling"] = json!(null);
        cfg["sliding_window"] = json!(window);
        cfg["torch_dtype"] = json!(if sharded { "bfloat16" } else { "float32" });
        cfg["resid_pdrop"] = json!(0.);
        cfg["embd_pdrop"] = json!(0.);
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
        if sharded {
            let qkv = tensors
                .iter_mut()
                .find(|t| t.name == "model.layers.0.self_attn.qkv_proj.weight")
                .unwrap();
            qkv.shape.swap(0, 1);
            write_checkpoint(invalid.path(), &cfg, &tensors, false);
            reject(invalid.path(), "expected BFloat16");
        } else {
            cfg["rope_scaling"] = json!({"type": "longrope"});
            write_checkpoint(invalid.path(), &cfg, &tensors, false);
            reject(
                invalid.path(),
                "rope_scaling.rope_type=\"longrope\" is unsupported",
            );
        }
    }
}
