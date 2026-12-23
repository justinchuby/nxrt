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
        let fixture = oracle::cohere(LAYERS, qk_norm, gain, base);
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

#[test]
fn cohere2_only_rotates_effective_sliding_attention_layers() {
    for (windows, explicit, legacy, overrides) in [
        (
            vec![Some(4096), Some(4096), Some(4096), None],
            None,
            None,
            None,
        ),
        (vec![Some(2), None], None, Some(2), Some(json!(2))),
        (
            vec![None, Some(3)],
            Some(["full_attention", "sliding_attention"]),
            None,
            Some(json!(3)),
        ),
        (
            vec![None, None],
            Some(["full_attention", "full_attention"]),
            None,
            Some(Value::Null),
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let layers = windows.len();
        let mut fixture = oracle::cohere(layers, false, 0.0625, 10_000.);
        fixture.layer_windows = Some(windows.clone());
        fixture.layers_without_rotary = windows
            .iter()
            .enumerate()
            .filter_map(|(i, window)| window.is_none().then_some(i))
            .collect();
        let first_full = fixture.layers_without_rotary[0];
        let mut config = json!({
            "model_type":"cohere2", "architectures":["Cohere2ForCausalLM"],
            "hidden_size":fixture.hidden, "intermediate_size":23,
            "num_attention_heads":fixture.hidden / fixture.head_dims[0],
            "num_key_value_heads":fixture.kv_heads, "num_hidden_layers":layers,
            "max_position_embeddings":CONTEXT, "vocab_size":fixture.vocab, "dtype":"float32",
        });
        if let Some(window) = overrides {
            config["sliding_window"] = window;
        }
        if let Some(layers) = explicit {
            config["layer_types"] = json!(layers);
        }
        if let Some(period) = legacy {
            config["sliding_window_pattern"] = json!(period);
        }
        let tensors = hf_tensors(&fixture, false, "F32");
        let files = write_checkpoint(root.path(), &config, &tensors, false);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(&imported, &tensors, &files, &admission, 1, true);
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        let distances: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "Attention")
            .map(|(_, n)| n.attr("left_window_size").and_then(Attribute::as_int))
            .collect();
        assert_eq!(
            distances,
            windows
                .iter()
                .map(|w| w.map(|n| n as i64 - 1))
                .collect::<Vec<_>>(),
        );
        let rotations: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "RotaryEmbedding")
            .map(|(_, n)| n.attr("interleaved").and_then(Attribute::as_int))
            .collect();
        assert_eq!(
            rotations,
            vec![Some(1); 2 * windows.iter().flatten().count()]
        );
        let oracle = |f: &oracle::Fixture| {
            f.reference_positions(
                &[1, 3, 2, 5, 4],
                &[0, 2, 5, 8, 11],
                1.,
                DataType::Float32.to_onnx(),
            )
        };
        let expected = oracle(&fixture);
        let mut wrong = fixture.clone();
        wrong.layers_without_rotary.clear();
        let key = format!("present.{first_full}.key");
        assert!(
            expected[&key]
                .iter()
                .zip(&oracle(&wrong)[&key])
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        if windows.iter().flatten().any(|&width| width < 5) {
            let mut wrong = fixture.clone();
            wrong.layer_windows = None;
            assert!(
                expected["logits"]
                    .iter()
                    .zip(&oracle(&wrong)["logits"])
                    .any(|(a, b)| (a - b).abs() > 0.0001)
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
    }
}
