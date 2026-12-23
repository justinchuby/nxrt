use super::{
    Admission, HEADS, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, VOCAB, gelu_exact,
    reference_encoder, weights, write_mapped_checkpoint_with_positions,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_masked_lm_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, sync::Arc};

fn config() -> Value {
    json!({
        "model_type":"bert-generation", "architectures":["BertGenerationEncoder"],
        "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE,
        "num_hidden_layers":LAYERS, "num_attention_heads":HEADS,
        "vocab_size":VOCAB, "max_position_embeddings":POSITIONS,
        "pad_token_id":0, "use_cache":true, "position_embedding_type":"absolute",
        "dtype":"float32"
    })
}

#[test]
fn bert_generation_imports_bidirectional_features_without_segment_ids() {
    let mut weights = weights();
    weights
        .remove("embeddings.token_type_embeddings.weight")
        .unwrap();
    let ids = [2, 1, 4, 3];
    let keep = [1, 0, 1, 1];
    let shape = [1, ids.len()];
    let expected = reference_encoder(&weights, &ids, None, None, &keep, 1e-12, gelu_exact);
    let ids = Tensor::from_i64(&shape, &ids).unwrap();
    let keep = Tensor::from_i64(&shape, &keep).unwrap();
    let positions: Vec<_> = (0..POSITIONS as i64).collect();
    for prefix in ["", "bert."] {
        let root = tempfile::tempdir().unwrap();
        let key = |name: &str| format!("{prefix}{name}");
        let position_ids = key("embeddings.position_ids");
        write_mapped_checkpoint_with_positions(
            root.path(),
            &weights,
            &config(),
            |name| Some(key(name)),
            &[],
            (!prefix.is_empty()).then_some((position_ids.as_str(), positions.as_slice())),
        );
        let imported =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        let graph = &imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|n| n.is_default_domain()));
        assert!(imported.weights.named_initializer(&position_ids).is_none());
        for (role, data) in &weights {
            let name = key(role);
            let bound = imported.weights.named_initializer(&name).unwrap();
            assert_eq!(bound.weight().dims(), data.shape);
            assert_eq!(
                imported.weights.bytes(bound.weight()).unwrap(),
                data.values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
                "{name}"
            );
            assert!(
                imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .is_some(),
                "{name}"
            );
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            assert_eq!(
                session
                    .inputs()
                    .iter()
                    .map(|port| port.name.as_str())
                    .collect::<Vec<_>>(),
                ["input_ids", "attention_mask"]
            );
            let outputs = session
                .run(&[("input_ids", &ids), ("attention_mask", &keep)])
                .unwrap();
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].shape, [1, shape[1], HIDDEN]);
            let actual = outputs[0].to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 0.00015,
                    "{optimization} hidden[{i}]: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn bert_generation_does_not_substitute_the_feature_graph_for_a_decoder_or_task_head() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("config.json");
    for field in ["is_decoder", "add_cross_attention", "is_encoder_decoder"] {
        let mut cfg = config();
        cfg[field] = json!(true);
        fs::write(&path, serde_json::to_vec(&cfg).unwrap()).unwrap();
        let Err(error) =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        else {
            panic!("must reject {field}=true");
        };
        assert!(format!("{error:#}").contains("requires a bidirectional standalone encoder"));
    }
    fs::write(&path, serde_json::to_vec(&config()).unwrap()).unwrap();
    let Err(error) =
        import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("must reject masked-language import");
    };
    assert!(format!("{error:#}").contains("has no prediction head"));
}
