use super::{Admission, HIDDEN, masked_lm::Family, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_sequence_classification_checkpoint,
    import_token_classification_checkpoint,
};
use serde_json::json;
use std::{fs, sync::Arc};

const LABELS: usize = 3;

fn project<const N: usize>(matrix: &[f32], bias: &[f32; N], x: &[f32]) -> Vec<f32> {
    matrix
        .chunks_exact(HIDDEN)
        .zip(bias)
        .map(|(row, bias)| row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + bias)
        .collect()
}

#[test]
fn classifiers_use_first_token_original_projection_and_source_activation() {
    let ids = [2, 1, 3];
    let mask = [1, 0, 1];
    let pad_positions = [2, 1, 3];
    let transform: [f32; HIDDEN * HIDDEN] =
        std::array::from_fn(|i| if i / HIDDEN == i % HIDDEN { 0.75 } else { 0. });
    let transform_bias = [-2., 0.5, 0.35, 0.42];
    let classifier: [f32; LABELS * HIDDEN] =
        std::array::from_fn(|i| ((i * 11 + 3) % 19) as f32 * 0.05 - 0.29);
    let classifier_bias = [0.15, 0.09, -0.05];

    for (family, class, transform_role, classifier_role) in [
        (
            Family::Bert,
            "BertForSequenceClassification",
            "bert.pooler.dense",
            "classifier",
        ),
        (
            Family::MegatronBert,
            "MegatronBertForSequenceClassification",
            "bert.pooler.dense",
            "classifier",
        ),
        (
            Family::DistilBert,
            "DistilBertForSequenceClassification",
            "pre_classifier",
            "classifier",
        ),
        (
            Family::Roberta,
            "RobertaForSequenceClassification",
            "classifier.dense",
            "classifier.out_proj",
        ),
        (
            Family::Data2VecText,
            "Data2VecTextForSequenceClassification",
            "classifier.dense",
            "classifier.out_proj",
        ),
        (
            Family::XlmRoberta,
            "XLMRobertaForSequenceClassification",
            "classifier.dense",
            "classifier.out_proj",
        ),
        (
            Family::XlmRobertaXl,
            "XLMRobertaXLForSequenceClassification",
            "classifier.dense",
            "classifier.out_proj",
        ),
        (
            Family::RobertaPreLayerNorm,
            "RobertaPreLayerNormForSequenceClassification",
            "classifier.dense",
            "classifier.out_proj",
        ),
        (
            Family::Camembert,
            "CamembertForSequenceClassification",
            "classifier.dense",
            "classifier.out_proj",
        ),
    ] {
        let weights = family.fixture();
        let types = family.segment_ids();
        let root = tempfile::tempdir().unwrap();
        let mut config = family.config(true);
        config["architectures"] = json!([class]);
        config["id2label"] = json!({"0":"negative","1":"neutral","2":"positive"});
        config["label2id"] = json!({"negative":0,"neutral":1,"positive":2});
        let names = [
            format!("{transform_role}.weight"),
            format!("{transform_role}.bias"),
            format!("{classifier_role}.weight"),
            format!("{classifier_role}.bias"),
        ];
        let extra: &[(&str, &[usize], &[f32])] = &[
            (&names[0], &[HIDDEN, HIDDEN], &transform),
            (&names[1], &[HIDDEN], &transform_bias),
            (&names[2], &[LABELS, HIDDEN], &classifier),
            (&names[3], &[LABELS], &classifier_bias),
        ];
        write_mapped_checkpoint(root.path(), &weights, &config, |key| family.key(key), extra);
        let imported = import_sequence_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(imported.model.output_dim, LABELS);
        assert_eq!(imported.model.output_name, "logits");
        assert_eq!(imported.model.output_vocab, None);
        for &(name, _, values) in extra {
            let weight = imported.weights.named_initializer(name).unwrap();
            let bytes = values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(imported.weights.bytes(weight.weight()).unwrap(), bytes);
            assert!(
                imported
                    .weights
                    .external_mmap_provenance(weight.weight())
                    .is_some()
            );
        }

        let distil = matches!(family, Family::DistilBert);
        let hidden = family.reference(&weights, &ids, &types, &mask, &pad_positions);
        let predict = |token, relu| {
            let mut projected = project(
                &transform,
                &transform_bias,
                &hidden[token * HIDDEN..(token + 1) * HIDDEN],
            );
            for value in &mut projected {
                *value = if relu { value.max(0.) } else { value.tanh() };
            }
            project(&classifier, &classifier_bias, &projected)
        };
        let expected = predict(0, distil);
        let differs = |alternative: Vec<f32>| {
            expected
                .iter()
                .zip(alternative)
                .any(|(a, b)| (a - b).abs() > 0.001)
        };
        assert!(
            differs(predict(1, distil)) || differs(predict(2, distil)),
            "{class} fixture must distinguish a non-first token"
        );
        assert!(
            differs(predict(0, !distil)),
            "{class} fixture must distinguish the classifier activation"
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        let ids = Tensor::from_i64(&[1, 3], &ids).unwrap();
        let mask = Tensor::from_i64(&[1, 3], &mask).unwrap();
        let types = Tensor::from_i64(&[1, 3], &types).unwrap();
        let mut inputs = vec![("input_ids", &ids), ("attention_mask", &mask)];
        if !distil {
            inputs.push(("token_type_ids", &types));
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let outputs = session.run(&inputs).unwrap();
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].dtype, DataType::Float32);
            assert_eq!(outputs[0].shape, [1, LABELS]);
            for (index, (got, want)) in outputs[0]
                .to_vec_f32()
                .into_iter()
                .zip(&expected)
                .enumerate()
            {
                assert!(
                    got.is_finite() && (got - want).abs() < 0.00015,
                    "{class} {optimization} logits[{index}]: {got} vs {want}"
                );
            }
        }
        config["num_labels"] = json!(2);
        fs::write(
            root.path().join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        let error = import_sequence_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("label count must agree with the checkpoint label IDs");
        assert!(format!("{error:#}").contains("id2label"));
    }
}

#[test]
fn token_classifiers_project_all_rows_without_pooling_or_activation() {
    let ids = [2, 1, 3];
    let mask = [1, 0, 1];
    let pad_positions = [2, 1, 3];
    let classifier = std::array::from_fn::<_, { LABELS * HIDDEN }, _>(|i| {
        ((i * 11 + 3) % 19) as f32 * 0.05 - 0.29
    });
    let bias = [0.15, 0.09, -0.05];

    for (family, class) in [
        (Family::Bert, "BertForTokenClassification"),
        (Family::MegatronBert, "MegatronBertForTokenClassification"),
        (Family::DistilBert, "DistilBertForTokenClassification"),
        (Family::Roberta, "RobertaForTokenClassification"),
        (Family::Data2VecText, "Data2VecTextForTokenClassification"),
        (Family::XlmRoberta, "XLMRobertaForTokenClassification"),
        (Family::XlmRobertaXl, "XLMRobertaXLForTokenClassification"),
        (
            Family::RobertaPreLayerNorm,
            "RobertaPreLayerNormForTokenClassification",
        ),
        (Family::Camembert, "CamembertForTokenClassification"),
    ] {
        let weights = family.fixture();
        let types = family.segment_ids();
        let root = tempfile::tempdir().unwrap();
        let mut config = family.config(true);
        config["architectures"] = json!([class]);
        config["id2label"] = json!({"0":"O","1":"B-ORG","2":"I-ORG"});
        config["label2id"] = json!({"O":0,"B-ORG":1,"I-ORG":2});
        let extra: &[(&str, &[usize], &[f32])] = &[
            ("classifier.weight", &[LABELS, HIDDEN], &classifier),
            ("classifier.bias", &[LABELS], &bias),
        ];
        write_mapped_checkpoint(root.path(), &weights, &config, |key| family.key(key), extra);
        let imported = import_token_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(imported.model.output_dim, LABELS);
        assert_eq!(imported.model.output_name, "logits");
        assert_eq!(imported.model.output_vocab, None);
        for &(name, _, values) in extra {
            let bound = imported.weights.named_initializer(name).unwrap();
            let bytes = values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(imported.weights.bytes(bound.weight()).unwrap(), bytes);
            assert!(
                imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .is_some()
            );
        }
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(features.model.output_name, "hidden_states");
        assert!(
            features
                .weights
                .named_initializer("classifier.weight")
                .is_none()
        );
        assert!(
            features
                .weights
                .named_initializer("classifier.bias")
                .is_none()
        );
        let wrong_task = import_sequence_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .unwrap();
        assert!(
            format!("{wrong_task:#}").contains("use the ForSequenceClassification architecture")
        );

        let distil = matches!(family, Family::DistilBert);
        let hidden = family.reference(&weights, &ids, &types, &mask, &pad_positions);
        let expected = hidden
            .chunks_exact(HIDDEN)
            .flat_map(|x| project(&classifier, &bias, x))
            .collect::<Vec<_>>();
        assert!(expected[LABELS..2 * LABELS].iter().any(|x| x.abs() > 0.01));
        assert!(
            expected[..LABELS]
                .iter()
                .zip(&expected[2 * LABELS..])
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        let ids = Tensor::from_i64(&[1, 3], &ids).unwrap();
        let mask = Tensor::from_i64(&[1, 3], &mask).unwrap();
        let types = Tensor::from_i64(&[1, 3], &types).unwrap();
        let mut inputs = vec![("input_ids", &ids), ("attention_mask", &mask)];
        if !distil {
            inputs.push(("token_type_ids", &types));
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let out = session.run(&inputs).unwrap();
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].dtype, DataType::Float32);
            assert_eq!(out[0].shape, [1, 3, LABELS]);
            for (i, (actual, want)) in out[0].to_vec_f32().iter().zip(&expected).enumerate() {
                assert!(
                    (actual - want).abs() < 0.00015,
                    "{class} {optimization} logits[{i}]: {actual} vs {want}"
                );
            }
        }
    }
}
