use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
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
    let mut session = InferenceSession::builder()
        .model_graph(model.graph, model.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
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
