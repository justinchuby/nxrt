use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::Tensor;
use onnx_transformers_importer::{ImportOptions, import_jev_decision_head_checkpoint};
use serde_json::json;
use std::{fs, sync::Arc};

#[test]
fn jev_reads_only_original_sidecar_and_compacts_marked_options() {
    let root = tempfile::tempdir().unwrap();
    let mut sidecar = json!({
        "hidden_size": 2, "softcap": 2.,
        "slots": {"num_slots": 6, "ranges": {"noul": [0, 2], "score": [2, 4], "choice": [4, 6]}},
        "kinds": ["noul", "choice", "score"], "weights_mode": "unmerged",
    });
    let weights = Weights::from([
        (
            "proj.weight".into(),
            SourceTensor {
                shape: vec![6, 2],
                values: vec![0.25, 1., 0.5, 0., 1., 1., -0.5, 0.75, 1., -1., -1., 1.],
            },
        ),
        (
            "proj.bias".into(),
            SourceTensor {
                shape: vec![6],
                values: vec![0.5, -0.5, 0.25, 0.125, -0.25, 0.75],
            },
        ),
    ]);
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({"model_type": "qwen3_5_text"}),
        |key| Some(key.to_owned()),
        &[],
    );
    fs::rename(
        root.path().join("model.safetensors"),
        root.path().join("head.safetensors"),
    )
    .unwrap();
    let sidecar_path = root.path().join("judge_config.json");
    fs::write(&sidecar_path, serde_json::to_vec(&sidecar).unwrap()).unwrap();
    let import = || {
        import_jev_decision_head_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let model = import().unwrap();
    assert_eq!(model.hidden_size, 2);
    assert_eq!(model.graph.opset_import(""), Some(29));
    assert!(
        model
            .graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain())
    );
    for (key, tensor) in &weights {
        let weight = model.weights.named_initializer(key).unwrap();
        assert_eq!(weight.weight().dtype(), DataType::Float32);
        assert!(
            model
                .weights
                .external_mmap_provenance(weight.weight())
                .is_some()
        );
        assert_eq!(
            model.weights.bytes(weight.weight()).unwrap(),
            tensor
                .values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }
    let mut session = crate::checked_model(model.graph, model.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let hidden = Tensor::from_f32(&[1, 3, 2], &[0., 2., 4., 5., 3., 1.]).unwrap();
    let mark = Tensor::from_i64(&[1, 3], &[3, 1, 2]).unwrap();
    let count = Tensor::from_i64(&[1, 3], &[1, 2, 1]).unwrap();
    let kind = Tensor::from_i64(&[1, 3], &[1, 2, 0]).unwrap();
    let outputs = session
        .run(&[
            ("last_hidden_state", &hidden),
            ("marks", &mark),
            ("num_options", &count),
            ("question_type_ids", &kind),
        ])
        .unwrap();
    assert_eq!(outputs[0].shape, [4]);
    for (got, raw) in outputs[0]
        .to_vec_f32()
        .iter()
        .zip([1.75f32, 2.25, 1.625, 6.5])
    {
        let want = 2. * (raw / 2.).tanh();
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }
    sidecar["slots"]["ranges"]["score"] = json!([1, 4]);
    fs::write(&sidecar_path, serde_json::to_vec(&sidecar).unwrap()).unwrap();
    let error = import().err().expect("overlapping slot ranges are invalid");
    assert!(format!("{error:#}").contains("must partition"));
}

fn tiny_head(
    path: &std::path::Path,
) -> anyhow::Result<onnx_transformers_importer::ImportedJevDecisionHead> {
    onnx_transformers_importer::import_tiny_jev_decision_head_checkpoint(
        path,
        Arc::new(Admission),
        ImportOptions::default(),
    )
}

#[test]
fn tiny_jev_scores_each_batch_independently_and_masks_padding() {
    let root = tempfile::tempdir().unwrap();
    let mut config = json!({
        "model_type": "tiny_jev", "architectures": ["TinyJevModel"],
        "hidden_size": 2, "temperature": 0.5, "dtype": "bfloat16"
    });
    let weights = Weights::from([
        (
            "head.weight".into(),
            SourceTensor {
                shape: vec![1, 2],
                values: vec![1., -0.5],
            },
        ),
        (
            "head.bias".into(),
            SourceTensor {
                shape: vec![1],
                values: vec![0.25],
            },
        ),
    ]);
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config,
        |key| Some(key.to_owned()),
        &[],
    );
    let model = tiny_head(root.path()).unwrap();
    assert_eq!(model.graph.opset_import(""), Some(29));
    assert!(
        model
            .graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain())
    );
    let mut session = crate::checked_model(model.graph, model.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let hidden = Tensor::from_f32(
        &[2, 3, 2],
        &[0., 2., 4., 4., 3., 1., 2., 2., 0., 2., 8., 6.],
    )
    .unwrap();
    let positions = Tensor::from_i64(&[2, 3], &[2, 0, 1, 0, 1, 99]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![2, 3], &[1, 1, 1, 1, 1, 0]).unwrap();
    let output = session
        .run(&[
            ("last_hidden_state", &hidden),
            ("opt_positions", &positions),
            ("opt_mask", &mask),
        ])
        .unwrap();
    assert_eq!(output[0].shape, [2, 3]);
    let scores = output[0].to_vec_f32();
    let delta = 3. / 1.00001f32.sqrt();
    for (actual, expected) in scores
        .iter()
        .zip([0.5 + delta, 0.5 - delta, 0.5, 0.5, 0.5 - delta])
    {
        assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
    }
    assert_eq!(scores[5], f32::NEG_INFINITY);
    for (key, bad, diagnostic) in [
        ("temperature", json!(0), "temperature"),
        ("architectures", json!(["JevForDecision"]), "TinyJevModel"),
        ("hidden_size", json!(5), "head.weight"),
    ] {
        let previous = config[key].take();
        config[key] = bad;
        fs::write(
            root.path().join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        let error = tiny_head(root.path()).err().expect("invalid config");
        assert!(format!("{error:#}").contains(diagnostic), "{error:#}");
        config[key] = previous;
    }
}

#[test]
#[ignore = "requires NXRT_TINY_JEV_DIR pointing at lostargon/Tiny-Jev revision 62449fb"]
fn tiny_jev_published_weights_match_scalar_reference() {
    let root = std::env::var("NXRT_TINY_JEV_DIR").unwrap();
    let model = tiny_head(std::path::Path::new(&root)).unwrap();
    assert_eq!(model.hidden_size, 1024);
    assert!(
        model
            .weights
            .named_initializer("model.embed_tokens.weight")
            .is_none()
    );
    for name in ["head.weight", "head.bias"] {
        let weight = model.weights.named_initializer(name).unwrap();
        assert!(
            model
                .weights
                .external_mmap_provenance(weight.weight())
                .is_some()
        );
    }
    let mut session = crate::checked_model(model.graph, model.weights)
        .execution_provider(super::cpu_for_test("all"))
        .build()
        .unwrap();
    let values: Vec<_> = (0..3)
        .flat_map(|r| (0..1024).map(move |i| (((i + 3) * (r + 7)) % 17) as f32 - 8.))
        .collect();
    let hidden = Tensor::from_f32(&[1, 3, 1024], &values).unwrap();
    let positions = Tensor::from_i64(&[1, 3], &[2, 0, 1]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 3], &[1, 1, 1]).unwrap();
    let output = session
        .run(&[
            ("last_hidden_state", &hidden),
            ("opt_positions", &positions),
            ("opt_mask", &mask),
        ])
        .unwrap();
    // Float64 reference from the checkpoint bytes: (bias + W * (x - mean) / sqrt(var + 1e-5)) / 0.95.
    assert_eq!(output[0].shape, [1, 3]);
    for (actual, expected) in output[0]
        .to_vec_f32()
        .iter()
        .zip([1.1612316, -4.3046894, -2.5307705])
    {
        assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
    }
}

#[test]
#[ignore = "requires NXRT_TINY_JEV_DIR pointing at lostargon/Tiny-Jev revision 62449fb"]
fn tiny_jev_published_prompt_runs_without_vocabulary_projection() {
    let root = std::env::var("NXRT_TINY_JEV_DIR").unwrap();
    let model = onnx_transformers_importer::import_tiny_jev_checkpoint(
        std::path::Path::new(&root),
        Arc::new(Admission),
        ImportOptions {
            context_limit: std::num::NonZeroUsize::new(128),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(model.cue, " - correct?");
    assert_eq!(model.opt_token, "<opt>");
    assert_eq!(model.max_sequence_length, 128);
    assert_eq!(model.graph.inputs().len(), 3);
    assert_eq!(model.graph.outputs().len(), 1);
    // "Please refund my order." / "Does the customer want a refund?" / no, yes.
    let ids = [
        27, 2454, 397, 5501, 20965, 847, 1973, 13, 198, 522, 2454, 397, 27, 7841, 397, 21468, 279,
        6002, 1366, 264, 20965, 5267, 522, 7841, 397, 27, 2875, 397, 2152, 481, 4396, 30, 151669,
        198, 9693, 481, 4396, 30, 151669, 198, 522, 2875, 29,
    ];
    let tokens = Tensor::from_i64(&[1, ids.len()], &ids).unwrap();
    let positions = Tensor::from_i64(&[1, 2], &[31, 37]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 2], &[1, 1]).unwrap();
    let mut session = crate::checked_model(model.graph, model.weights)
        .execution_provider(super::cpu_for_test("all"))
        .build()
        .unwrap();
    let output = session
        .run(&[
            ("input_ids", &tokens),
            ("opt_positions", &positions),
            ("opt_mask", &mask),
        ])
        .unwrap();
    assert_eq!(output[0].shape, [1, 2]);
    let scores = output[0].to_vec_f32();
    // Independent Float64 evaluation with the original BF16 weights.
    for (actual, expected) in scores.iter().zip([-4.527014, 5.568573]) {
        assert!((actual - expected).abs() < 1e-3, "{scores:?} vs {expected}");
    }
}
