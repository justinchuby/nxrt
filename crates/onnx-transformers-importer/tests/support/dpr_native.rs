use super::{
    Admission, HEADS, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, VOCAB, gelu_exact,
    reference_encoder, weights, write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_encoder_checkpoint};
use serde_json::json;
use std::sync::Arc;

#[test]
fn dpr_returns_the_first_token_with_its_original_optional_projection() {
    let weights = weights();
    let ids = [2, 4, 1];
    let types = [1, 0, 1];
    let mask = [1, 1, 0];
    let expected = reference_encoder(&weights, &ids, Some(&types), None, &mask, 1e-12, gelu_exact);
    for (class, prefix, project) in [
        ("DPRQuestionEncoder", "question_encoder", true),
        ("DPRContextEncoder", "ctx_encoder", false),
    ] {
        let root = tempfile::tempdir().unwrap();
        let config = json!({
            "model_type":"dpr", "architectures":[class], "dtype":"float32",
            "hidden_size":HIDDEN, "num_hidden_layers":LAYERS, "num_attention_heads":HEADS,
            "intermediate_size":INTERMEDIATE, "max_position_embeddings":POSITIONS,
            "type_vocab_size":2, "vocab_size":VOCAB, "projection_dim":if project { 2 } else { 0 },
        });
        let proj = format!("{prefix}.encode_proj");
        let projection_weight = format!("{proj}.weight");
        let projection_bias = format!("{proj}.bias");
        let mut matrix = vec![0.; 2 * HIDDEN];
        matrix[1] = -2.;
        matrix[HIDDEN] = 0.5;
        matrix[HIDDEN + 2] = 0.75;
        let extra: &[(&str, &[usize], &[f32])] = if project {
            &[
                (&projection_weight, &[2, HIDDEN], &matrix),
                (&projection_bias, &[2], &[0.2, -0.3]),
            ]
        } else {
            &[]
        };
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &config,
            |key| Some(format!("{prefix}.bert_model.{key}")),
            extra,
        );
        let imported =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{class}: {e:#}"));
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|node| node.is_default_domain()));
        let width = if project { 2 } else { HIDDEN };
        assert_eq!(imported.model.output_dim, width);
        if project {
            let entry = imported
                .weights
                .named_initializer(&projection_weight)
                .unwrap();
            let (_, _, bytes) = imported
                .weights
                .external_mmap_provenance(entry.weight())
                .unwrap();
            assert_eq!(bytes, 2 * HIDDEN * 4);
        }
        let mut session = InferenceSession::builder()
            .model_graph(graph, imported.weights)
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        assert_eq!(session.outputs()[0].name, "pooler_output");
        let ids = Tensor::from_i64(&[1, 3], &ids).unwrap();
        let types = Tensor::from_i64(&[1, 3], &types).unwrap();
        let mask = Tensor::from_i64(&[1, 3], &mask).unwrap();
        let out = session
            .run(&[
                ("input_ids", &ids),
                ("attention_mask", &mask),
                ("token_type_ids", &types),
            ])
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].shape, [1, width]);
        let reference = if project {
            vec![
                0.2 - 2. * expected[1],
                -0.3 + 0.5 * expected[0] + 0.75 * expected[2],
            ]
        } else {
            expected[..HIDDEN].to_vec()
        };
        for (actual, expected) in out[0].to_vec_f32().into_iter().zip(reference) {
            assert!(
                (actual - expected).abs() < 5e-5,
                "{class}: {actual} != {expected}"
            );
        }
    }
}
