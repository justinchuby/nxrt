use super::{
    Admission, CONTEXT, LAYERS, assert_original, check_trace, hf_tensors_with_keys, oracle, reject,
    write_checkpoint,
};
use onnx_transformers_importer::{ImportOptions, import_checkpoint};
use serde_json::json;
use std::{num::NonZeroUsize, sync::Arc};

#[test]
fn bloom_preserves_grouped_qkv_and_chronological_alibi_with_embedding_norm() {
    for bare in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::bloom(bare);
        let prefix = if bare { "" } else { "transformer." };
        let dtype = if bare { "F16" } else { "F32" };
        let tensors = hf_tensors_with_keys(&fixture, false, dtype, |key| match key {
            "token_embd.weight" => format!("{prefix}word_embeddings.weight"),
            "output.weight" => "lm_head.weight".into(),
            "output_norm.weight" => format!("{prefix}ln_f.weight"),
            "output_norm.bias" => format!("{prefix}ln_f.bias"),
            "embedding_norm.weight" => format!("{prefix}word_embeddings_layernorm.weight"),
            "embedding_norm.bias" => format!("{prefix}word_embeddings_layernorm.bias"),
            _ => {
                let mut parts = key.split('.');
                assert_eq!(parts.next(), Some("blk"));
                let layer = parts.next().unwrap();
                let role = match parts.next().unwrap() {
                    "attn_norm" => "input_layernorm",
                    "ffn_norm" => "post_attention_layernorm",
                    "attn_qkv" => "self_attention.query_key_value",
                    "attn_output" => "self_attention.dense",
                    "ffn_up" => "mlp.dense_h_to_4h",
                    "ffn_down" => "mlp.dense_4h_to_h",
                    _ => panic!("unexpected BLOOM fixture tensor {key}"),
                };
                let suffix = parts.next().unwrap();
                format!("{prefix}h.{layer}.{role}.{suffix}")
            }
        });
        if bare {
            for values in fixture.weights.values_mut() {
                values
                    .iter_mut()
                    .for_each(|v| *v = half::f16::from_f32(*v).to_f32());
            }
        }
        let mut cfg = json!({
            "model_type": "bloom", "architectures": ["BloomForCausalLM"],
            "n_layer": LAYERS, "num_attention_heads": fixture.kv_heads,
            "vocab_size": fixture.vocab, "apply_residual_connection_post_layernorm": false,
            "attention_softmax_in_fp32": true, "pretraining_tp": 1,
        });
        if bare {
            cfg["n_embed"] = json!(fixture.hidden);
            cfg["n_inner"] = json!(null);
            cfg["offset_alibi"] = json!(100);
        } else {
            cfg["hidden_size"] = json!(fixture.hidden);
            cfg["tie_word_embeddings"] = json!(false);
            cfg["dtype"] = json!("float32");
        }
        let windows = write_checkpoint(root.path(), &cfg, &tensors, false);
        if bare {
            reject(root.path(), "set ImportOptions.context_limit");
        }
        let admission = Arc::new(Admission::default());
        let options = ImportOptions {
            context_limit: NonZeroUsize::new(CONTEXT),
            ..Default::default()
        };
        super::dense_history::check_key_bias(root.path(), options, &fixture).unwrap();
        let imported = import_checkpoint(root.path(), admission.clone(), options)
            .unwrap_or_else(|error| panic!("{error:#}"));
        assert_original(&imported, &tensors, &windows, &admission, 1, bare);
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain() && n.op_type != "RotaryEmbedding")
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
        if !bare {
            let invalid = tempfile::tempdir().unwrap();
            cfg["apply_residual_connection_post_layernorm"] = json!(true);
            write_checkpoint(invalid.path(), &cfg, &tensors, false);
            let error = import_checkpoint(invalid.path(), Arc::new(Admission::default()), options)
                .err()
                .expect("BLOOM post-normalized residual must be rejected");
            assert!(format!("{error:#}").contains("apply_residual_connection_post_layernorm=true"));
        }
    }
}
