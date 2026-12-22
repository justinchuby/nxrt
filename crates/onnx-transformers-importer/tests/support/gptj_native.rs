use super::{
    Admission, CONTEXT, HEAD_KEY, LAYERS, assert_original, check_trace, hf_key,
    hf_tensors_with_keys, import, oracle, reject, write_checkpoint, write_config,
};
use nxrt_ir::{Attribute, DataType};
use serde_json::json;
use std::sync::Arc;

#[test]
fn gptj_preserves_adjacent_rotary_parallel_residual_and_head_bias() {
    for tied in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let fixture = oracle::gptj(tied);
        let head_width = fixture.head_dims[0];
        let width = fixture.rotary_width.unwrap_or(head_width);
        let mut config = json!({
            "model_type":"gptj", "architectures":["GPTJForCausalLM"],
            "n_embd":fixture.hidden, "n_inner":2 * fixture.hidden,
            "n_head":fixture.hidden / head_width, "n_layer":LAYERS, "n_positions":CONTEXT,
            "rotary":true, "rotary_dim":fixture.rotary_width, "scale_attn_weights":true,
            "vocab_size":fixture.vocab, "activation_function":"gelu_new",
            "layer_norm_epsilon":1e-5, "dtype":"float32", "tokenizer_class":"GPT2Tokenizer",
        });
        if tied {
            config["tie_word_embeddings"] = json!(true);
        }
        let tensors = hf_tensors_with_keys(&fixture, false, "F32", |key| match key {
            "token_embd.weight" => "transformer.wte.weight".into(),
            _ => hf_key(key)
                .replace("model.layers.", "transformer.h.")
                .replace("input_layernorm.", "ln_1.")
                .replace("self_attn.o_proj.", "attn.out_proj.")
                .replace("self_attn.", "attn.")
                .replace("model.norm.", "transformer.ln_f.")
                .replace(".mlp.up_proj.", ".mlp.fc_in.")
                .replace(".mlp.down_proj.", ".mlp.fc_out."),
        });
        let windows = write_checkpoint(root.path(), &config, &tensors, tied);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if tied { 2 } else { 1 },
            tied,
        );
        assert_eq!(imported.weights.named_initializer(HEAD_KEY).is_none(), tied);
        assert!(imported.weights.named_initializer("lm_head.bias").is_some());
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        let rotary: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "RotaryEmbedding")
            .map(|(_, n)| {
                (
                    n.attr("interleaved").and_then(Attribute::as_int),
                    n.attr("rotary_embedding_dim").and_then(Attribute::as_int),
                )
            })
            .collect();
        assert_eq!(rotary, vec![(Some(1), Some(width as i64)); 2 * LAYERS]);
        let mut wrong_layout = fixture.clone();
        wrong_layout.rotary_split_half = true;
        let expected =
            fixture.reference_positions(&[1, 3, 2], &[0, 2, 5], 1., DataType::Float32.to_onnx());
        let wrong = wrong_layout.reference_positions(
            &[1, 3, 2],
            &[0, 2, 5],
            1.,
            DataType::Float32.to_onnx(),
        );
        assert!(
            expected["present.0.key"]
                .iter()
                .zip(&wrong["present.0.key"])
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        config["rotary_dim"] = json!(head_width + 2);
        write_config(root.path(), &config);
        reject(
            root.path(),
            "must be positive, even, and at most head width",
        );
    }
}
