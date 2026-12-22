use super::{
    Admission, CONTEXT, HEAD_KEY, LAYERS, assert_original, check_trace, hf_tensors, import, oracle,
    reject, write_checkpoint, write_config,
};
use nxrt_ir::{Attribute, DataType};
use serde_json::{Value, json};
use std::sync::Arc;

#[test]
fn cohere_preserves_adjacent_rotary_qk_norm_and_direct_logits_scale() {
    for (qk_norm, gain, base) in [(false, 0.0625, 500_000.), (true, 0.31, 19_000.)] {
        let root = tempfile::tempdir().unwrap();
        let fixture = oracle::cohere(qk_norm, gain, base);
        let head_width = fixture.head_dims[0];
        let mut config = json!({
            "model_type":"cohere", "architectures":["CohereForCausalLM"],
            "hidden_size":fixture.hidden, "intermediate_size":23,
            "num_attention_heads":fixture.hidden / head_width, "num_key_value_heads":fixture.kv_heads,
            "num_hidden_layers":LAYERS, "max_position_embeddings":CONTEXT, "vocab_size":fixture.vocab,
            "layer_norm_eps":1e-5, "attention_bias":qk_norm, "dtype":"float32",
        });
        if qk_norm {
            config["rope_theta"] = json!(base);
            config["use_qk_norm"] = json!(true);
            config["logit_scale"] = json!(gain);
        }
        let tensors = hf_tensors(&fixture, false, "F32");
        let windows = write_checkpoint(root.path(), &config, &tensors, qk_norm);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if qk_norm { 2 } else { 1 },
            true,
        );
        assert!(imported.weights.named_initializer(HEAD_KEY).is_none());
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        let rotary: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "RotaryEmbedding")
            .map(|(_, n)| n.attr("interleaved").and_then(Attribute::as_int))
            .collect();
        assert_eq!(rotary, vec![Some(1); 2 * LAYERS]);
        let mut wrong = fixture.clone();
        wrong.logits_gain = gain.recip();
        let reference = |f: &oracle::Fixture| {
            f.reference_positions(&[1, 3, 2], &[0, 2, 5], 1., DataType::Float32.to_onnx())
        };
        let expected = reference(&fixture);
        let wrong_gain = reference(&wrong);
        assert!(
            expected["logits"]
                .iter()
                .zip(&wrong_gain["logits"])
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        if qk_norm {
            wrong.qk_layer_norm = None;
            let missing_qk = reference(&wrong);
            assert!(
                expected["present.0.key"]
                    .iter()
                    .zip(&missing_qk["present.0.key"])
                    .any(|(a, b)| (a - b).abs() > 0.01)
            );
        }
        for opt in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                opt,
                &fixture,
                false,
            );
        }
        config["logit_scale"] = Value::Null;
        write_config(root.path(), &config);
        reject(root.path(), "logit_scale must be a finite number");
    }
}
