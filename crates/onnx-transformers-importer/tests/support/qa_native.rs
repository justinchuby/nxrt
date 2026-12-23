use super::{Admission, HIDDEN, masked_lm::Family, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, ImportedEncoderCheckpoint, import_encoder_checkpoint,
    import_question_answering_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

pub(super) const MATRIX: [f32; 2 * HIDDEN] = [0.2, -0.5, 0.8, 0.1, -0.3, 0.6, 0.48, -0.77];
pub(super) const BIAS: [f32; 2] = [0.17, -0.46];
pub(super) const TENSORS: &[(&str, &[usize], &[f32])] = &[
    ("qa_outputs.weight", &[2, HIDDEN], &MATRIX),
    ("qa_outputs.bias", &[2], &BIAS),
];

pub(super) fn check_span(
    checkpoint: &ImportedEncoderCheckpoint,
    ids: &[i64],
    keep: &[i64],
    types: Option<&[i64]>,
    hidden: &[f32],
) {
    let graph = &checkpoint.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(graph.nodes().values().all(|node| node.is_default_domain()));
    assert_eq!(checkpoint.model.output_name, "start_logits");
    assert_eq!(checkpoint.model.output_vocab, None);
    for (name, shape, values) in TENSORS {
        let weight = checkpoint.weights.named_initializer(name).unwrap();
        assert_eq!(weight.weight().dims(), *shape);
        assert_eq!(
            checkpoint.weights.bytes(weight.weight()).unwrap(),
            values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert!(
            checkpoint
                .weights
                .external_mmap_provenance(weight.weight())
                .is_some()
        );
    }

    let shape = [1, ids.len()];
    assert_eq!(hidden.len(), ids.len() * HIDDEN);
    let expected: Vec<Vec<f32>> = MATRIX
        .chunks_exact(HIDDEN)
        .zip(BIAS)
        .map(|(projection, bias)| {
            hidden
                .chunks_exact(HIDDEN)
                .map(|row| row.iter().zip(projection).map(|(x, w)| x * w).sum::<f32>() + bias)
                .collect()
        })
        .collect();
    assert!(
        expected[0]
            .iter()
            .zip(&expected[1])
            .any(|(a, b)| (a - b).abs() > 0.03)
    );
    let ids = Tensor::from_i64(&shape, ids).unwrap();
    let keep = Tensor::from_i64(&shape, keep).unwrap();
    let types = types.map(|t| Tensor::from_i64(&shape, t).unwrap());
    let mut inputs = vec![("input_ids", &ids), ("attention_mask", &keep)];
    if let Some(types) = &types {
        inputs.push(("token_type_ids", types));
    }
    for optimization in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), checkpoint.weights.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", optimization)
            .build()
            .unwrap();
        assert!(
            session
                .outputs()
                .iter()
                .map(|output| output.name.as_str())
                .eq(["start_logits", "end_logits"])
        );
        let outputs = session.run(&inputs).unwrap();
        assert_eq!(outputs.len(), 2);
        for (i, (out, want)) in outputs.iter().zip(&expected).enumerate() {
            assert_eq!(out.dtype, DataType::Float32);
            assert_eq!(out.shape, shape);
            let actual = out.to_vec_f32();
            assert_eq!(actual.len(), want.len());
            for (p, (&a, &b)) in actual.iter().zip(want).enumerate() {
                assert!(
                    (a - b).abs() < 5e-4,
                    "{optimization} span[{i}][{p}]: Native={a} scalar={b}"
                );
            }
        }
    }
}

#[test]
fn span_prediction_keeps_source_rows_and_separate_rank_two_ports() {
    let ids = [2, 1, 3];
    let keep = [0, 1, 1];
    let pad_positions = [2, 1, 3];
    for (family, class) in [
        (Family::Bert, "BertForQuestionAnswering"),
        (Family::MegatronBert, "MegatronBertForQuestionAnswering"),
        (Family::DistilBert, "DistilBertForQuestionAnswering"),
        (Family::Roberta, "RobertaForQuestionAnswering"),
        (
            Family::RobertaPreLayerNorm,
            "RobertaPreLayerNormForQuestionAnswering",
        ),
        (Family::XlmRoberta, "XLMRobertaForQuestionAnswering"),
        (Family::XlmRobertaXl, "XLMRobertaXLForQuestionAnswering"),
        (Family::Camembert, "CamembertForQuestionAnswering"),
        (Family::Data2VecText, "Data2VecTextForQuestionAnswering"),
    ] {
        let root = tempfile::tempdir().unwrap();
        let weights = family.fixture();
        let types = family.segment_ids();
        let mut config = family.config(true);
        config["architectures"] = json!([class]);
        let mut extra = TENSORS.to_vec();
        if matches!(family, Family::Bert) {
            extra.extend([
                (
                    "bert.pooler.dense.weight",
                    &[HIDDEN, HIDDEN][..],
                    &[0.2; HIDDEN * HIDDEN][..],
                ),
                ("bert.pooler.dense.bias", &[HIDDEN][..], &[0.3; HIDDEN][..]),
            ]);
        }
        write_mapped_checkpoint(root.path(), &weights, &config, |n| family.key(n), &extra);
        let qa = import_question_answering_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{class}: {e:#}"));
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{class}: {e:#}"));
        for (name, _, _) in extra {
            assert!(features.weights.named_initializer(name).is_none());
            if name.contains("pooler") {
                assert!(qa.weights.named_initializer(name).is_none());
            }
        }
        let hidden = family.reference(&weights, &ids, &types, &keep, &pad_positions);
        check_span(
            &qa,
            &ids,
            &keep,
            (!matches!(family, Family::DistilBert)).then_some(types.as_slice()),
            &hidden,
        );
    }
}

#[test]
fn span_prediction_rejects_nonbinary_label_metadata_and_other_task_heads() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = Family::Bert.config(true);
    cfg["architectures"] = json!(["BertForQuestionAnswering"]);
    cfg["id2label"] = json!({"0":"a","1":"b","2":"c"});
    let path = root.path().join("config.json");
    std::fs::write(&path, cfg.to_string()).unwrap();
    let error = import_question_answering_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .err()
    .expect("span task must have two rows before reading weights");
    assert!(format!("{error:#}").contains("requires two output rows"));
    cfg["architectures"] = json!(["BertForTokenClassification"]);
    std::fs::write(&path, cfg.to_string()).unwrap();
    let error = import_question_answering_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .err()
    .expect("token classifier is not a span predictor");
    assert!(format!("{error:#}").contains("use the ForQuestionAnswering architecture"));
}
