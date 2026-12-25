use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_lightglue_assignment_checkpoint};
use serde_json::json;
use std::sync::Arc;

#[test]
fn lightglue_assignment_respects_reciprocity_and_empty_masked_pairs() {
    let root = tempfile::tempdir().unwrap();
    let weights: Weights = [
        ("final_projection.weight", vec![2, 2], vec![1., 0., 0., 1.]),
        ("final_projection.bias", vec![2], vec![0.; 2]),
        ("matchability.weight", vec![1, 2], vec![0.; 2]),
        ("matchability.bias", vec![1], vec![0.]),
    ]
    .into_iter()
    .map(|(key, shape, values)| (key.into(), SourceTensor { shape, values }))
    .collect();
    let prefix = "match_assignment_layers.1.";
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({
            "model_type": "lightglue", "architectures": ["LightGlueForKeypointMatching"],
            "torch_dtype": "float32", "descriptor_dim": 2, "num_hidden_layers": 2, "filter_threshold": 0.1
        }),
        |key| Some(format!("{prefix}{key}")),
        &[("unrelated.weight", &[1], &[1.])],
    );
    let imported = import_lightglue_assignment_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        None,
        true,
    )
    .unwrap();
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain())
    );
    assert!(
        imported
            .weights
            .named_initializer("unrelated.weight")
            .is_none()
    );
    let key = format!("{prefix}final_projection.weight");
    let owned = imported.weights.named_initializer(&key).unwrap();
    assert!(
        imported
            .weights
            .external_mmap_provenance(owned.weight())
            .is_some()
    );
    let mut session = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let pair = [1., 0., 0., 1., 0., 1., 1., 0.];
    let x = Tensor::from_f32(&[2, 2, 2, 2], &pair.repeat(2)).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![2, 2, 2], &[1, 1, 1, 1, 1, 1, 0, 0]).unwrap();
    let got = session
        .run(&[("descriptors", &x), ("mask", &mask)])
        .unwrap();
    assert_eq!(got[0].shape, [2, 2, 2]);
    let ids: Vec<_> = got[0]
        .as_bytes()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(ids, [1, 0, 1, 0, -1, -1, -1, -1]);
    let confidence = (1. / (1. + (-2f32.sqrt().recip()).exp())).powi(2) / 4.;
    for (score, want) in got[1]
        .to_vec_f32()
        .into_iter()
        .zip([confidence; 4].into_iter().chain([0.; 4]))
    {
        assert!((score - want).abs() < 1e-6, "{score} vs {want}");
    }
}
