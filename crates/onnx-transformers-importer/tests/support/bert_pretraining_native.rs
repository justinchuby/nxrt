use super::{
    Admission, EPSILON, HIDDEN, SourceTensor, VOCAB, Weights, albert::check_native, linear,
    masked_lm::Family, norm, tanh_gelu, write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_bert_pretraining_checkpoint, import_encoder_checkpoint,
    import_masked_lm_checkpoint, import_next_sentence_prediction_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

const TRANSFORM: &str = "cls.predictions.transform.dense";
const HEAD_NORM: &str = "cls.predictions.transform.LayerNorm";
const POOLER: &str = "pooler.dense";
const SENTENCE: &str = "cls.seq_relationship";
const WORDS: &str = "embeddings.word_embeddings.weight";

fn put(w: &mut Weights, name: &str, dims: &[usize], seed: usize) {
    let values = (0..dims.iter().product())
        .map(|i| ((i * 13 + seed * 5) % 29) as f32 * 0.079 - 0.91)
        .collect();
    w.insert(
        name.into(),
        SourceTensor {
            shape: dims.to_vec(),
            values,
        },
    );
}

fn fixture(family: Family) -> Weights {
    let mut w = family.fixture();
    for (stem, width, seed) in [
        (TRANSFORM, HIDDEN, 3),
        (POOLER, HIDDEN, 5),
        (SENTENCE, 2, 7),
    ] {
        put(&mut w, &format!("{stem}.weight"), &[width, HIDDEN], seed);
        put(&mut w, &format!("{stem}.bias"), &[width], seed + 1);
    }
    put(&mut w, &format!("{HEAD_NORM}.weight"), &[HIDDEN], 13);
    put(&mut w, &format!("{HEAD_NORM}.bias"), &[HIDDEN], 15);
    put(&mut w, "cls.predictions.bias", &[VOCAB], 17);
    w
}

fn key(family: Family, role: &str) -> String {
    let name = if role.starts_with("cls.") {
        role.to_owned()
    } else {
        family.key(role).unwrap()
    };
    if matches!(family, Family::Bert) {
        name.replace(".LayerNorm.weight", ".LayerNorm.gamma")
            .replace(".LayerNorm.bias", ".LayerNorm.beta")
    } else {
        name
    }
}

#[test]
fn original_bert_pretraining_preserves_legacy_norms_and_both_task_ports() {
    let ids = [2, 1, 3];
    let keep = [1, 0, 1];
    let shape = [1, ids.len()];
    let ids_tensor = Tensor::from_i64(&shape, &ids).unwrap();
    let keep_tensor = Tensor::from_i64(&shape, &keep).unwrap();
    for (family, stem) in [
        (Family::Bert, "Bert"),
        (Family::MegatronBert, "MegatronBert"),
    ] {
        let w = fixture(family);
        let root = tempfile::tempdir().unwrap();
        let types = family.segment_ids();
        let types_tensor = Tensor::from_i64(&shape, &types).unwrap();
        let mut cfg = family.config(true);
        cfg["architectures"] = json!([format!("{stem}ForPreTraining")]);
        write_mapped_checkpoint(root.path(), &w, &cfg, |n| Some(key(family, n)), &[]);
        let imported = import_bert_pretraining_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let hidden = family.reference(&w, &ids, &types, &keep, &[0, 1, 2]);
        let masked: Vec<_> = hidden
            .chunks_exact(HIDDEN)
            .flat_map(|x| {
                let x: Vec<_> = linear(&w, TRANSFORM, x)
                    .into_iter()
                    .map(tanh_gelu)
                    .collect();
                let x = norm(&w, HEAD_NORM, &x, EPSILON);
                w[WORDS]
                    .values
                    .chunks_exact(HIDDEN)
                    .zip(&w["cls.predictions.bias"].values)
                    .map(|(row, bias)| row.iter().zip(&x).map(|(v, x)| v * x).sum::<f32>() + bias)
                    .collect::<Vec<_>>()
            })
            .collect();
        let pooled: Vec<_> = linear(&w, POOLER, &hidden[..HIDDEN])
            .into_iter()
            .map(f32::tanh)
            .collect();
        let sentence = linear(&w, SENTENCE, &pooled);
        assert_eq!(imported.model.graph.opset_import(""), Some(29));
        assert!(
            imported
                .model
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        assert_eq!(imported.model.output_name, "prediction_logits");
        assert_eq!(imported.model.output_vocab, Some(VOCAB));
        assert!(
            imported
                .weights
                .named_initializer("cls.predictions.decoder.weight")
                .is_none()
        );
        for (role, data) in &w {
            let name = key(family, role);
            let bound = imported.weights.named_initializer(&name).unwrap();
            assert_eq!(bound.weight().dims(), data.shape);
            assert_eq!(
                imported.weights.bytes(bound.weight()).unwrap(),
                data.values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            assert!(
                imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .is_some()
            );
        }
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.model.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            assert!(
                session
                    .outputs()
                    .iter()
                    .map(|p| p.name.as_str())
                    .eq(["prediction_logits", "seq_relationship_logits"])
            );
            let out = session
                .run(&[
                    ("input_ids", &ids_tensor),
                    ("attention_mask", &keep_tensor),
                    ("token_type_ids", &types_tensor),
                ])
                .unwrap();
            assert_eq!(out.len(), 2);
            for ((output, expected), dimensions) in out
                .iter()
                .zip([&masked, &sentence])
                .zip([vec![1, ids.len(), VOCAB], vec![1, 2]])
            {
                assert_eq!(output.shape, dimensions);
                let values = output.to_vec_f32();
                assert_eq!(values.len(), expected.len());
                for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{stem} {opt}[{i}]: Native={a} scalar={b}"
                    );
                }
            }
        }

        cfg["architectures"] = json!([format!("{stem}ForMaskedLM")]);
        std::fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
        let mlm =
            import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        for role in ["bert.pooler.dense.weight", "cls.seq_relationship.weight"] {
            assert!(mlm.weights.named_initializer(role).is_none());
            assert!(features.weights.named_initializer(role).is_none());
        }
        assert!(
            features
                .weights
                .named_initializer("cls.predictions.bias")
                .is_none()
        );
        check_native(&mlm, &ids, &types, &keep, &[1, ids.len(), VOCAB], &masked);
        check_native(
            &features,
            &ids,
            &types,
            &keep,
            &[1, ids.len(), HIDDEN],
            &hidden,
        );

        let nsp = tempfile::tempdir().unwrap();
        cfg["architectures"] = json!([format!("{stem}ForNextSentencePrediction")]);
        write_mapped_checkpoint(
            nsp.path(),
            &w,
            &cfg,
            |name| (!name.starts_with("cls.predictions.")).then(|| key(family, name)),
            &[],
        );
        let nsp = import_next_sentence_prediction_checkpoint(
            nsp.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(nsp.model.output_name, "logits");
        check_native(&nsp, &ids, &types, &keep, &[1, 2], &sentence);
    }
}

#[test]
fn bert_does_not_guess_between_conflicting_layernorm_spellings() {
    let family = Family::Bert;
    let root = tempfile::tempdir().unwrap();
    let w = fixture(family);
    write_mapped_checkpoint(
        root.path(),
        &w,
        &family.config(true),
        |n| Some(key(family, n)),
        &[("bert.embeddings.LayerNorm.weight", &[HIDDEN], &[1.; HIDDEN])],
    );
    let error =
        import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("two spellings must not silently alias");
    assert!(format!("{error:#}").contains("mixed or duplicate keys"));
}
