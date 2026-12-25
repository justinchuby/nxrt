use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_image_feature_checkpoint};
use serde_json::json;
use std::sync::Arc;

#[test]
fn internvl_vision_keeps_cls_patch_positions_and_two_layer_scales() {
    const STEM: &str = "embeddings.patch_embeddings.projection";
    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let mut put = |key: &str, size: &[usize], values: Vec<f32>| {
        assert_eq!(size.iter().product::<usize>(), values.len());
        weights.insert(
            key.to_owned(),
            SourceTensor {
                shape: size.to_vec(),
                values,
            },
        );
    };
    put(
        &format!("{STEM}.weight"),
        &[2, 3, 2, 2],
        (0..24).map(|i| (i as f32 - 10.) * 0.025).collect(),
    );
    put(&format!("{STEM}.bias"), &[2], vec![0.15, -0.2]);
    put("embeddings.cls_token", &[1, 1, 2], vec![0.3, -0.7]);
    put(
        "embeddings.position_embeddings",
        &[1, 5, 2],
        (0..10).map(|i| (i as f32 - 3.) * 0.08).collect(),
    );
    let layer = "encoder.layer.0";
    for norm in ["layernorm_before", "layernorm_after"] {
        put(&format!("{layer}.{norm}.weight"), &[2], vec![1.; 2]);
        put(&format!("{layer}.{norm}.bias"), &[2], vec![0.; 2]);
    }
    for role in ["q_proj", "k_proj", "v_proj", "projection_layer"] {
        put(
            &format!("{layer}.attention.{role}.weight"),
            &[2, 2],
            vec![0.; 4],
        );
    }
    put(
        &format!("{layer}.attention.projection_layer.bias"),
        &[2],
        vec![0.2, -0.6],
    );
    put(&format!("{layer}.lambda_1"), &[2], vec![0.5, 0.25]);
    put(&format!("{layer}.lambda_2"), &[2], vec![-0.5, 0.8]);
    put(&format!("{layer}.mlp.fc1.weight"), &[3, 2], vec![0.; 6]);
    put(&format!("{layer}.mlp.fc1.bias"), &[3], vec![0.; 3]);
    put(&format!("{layer}.mlp.fc2.weight"), &[2, 3], vec![0.; 6]);
    put(&format!("{layer}.mlp.fc2.bias"), &[2], vec![0.6, 0.8]);
    let config = json!({
        "model_type":"internvl_vision","architectures":["InternVLVisionModel"],"dtype":"float32",
        "hidden_size":2,"intermediate_size":3,"num_attention_heads":1,"num_hidden_layers":1,
        "image_size":[4,4],"patch_size":[2,2],"hidden_act":"quick_gelu"
    });
    write_mapped_checkpoint(root.path(), &weights, &config, |n| Some(n.into()), &[]);
    let m =
        import_image_feature_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(m.graph.opset_import(""), Some(29));
    assert!(m.graph.nodes().values().all(|n| n.is_default_domain()));
    let stem = m
        .weights
        .named_initializer(&format!("{STEM}.weight"))
        .unwrap();
    assert_eq!(
        m.weights.external_mmap_provenance(stem.weight()).unwrap().2,
        96
    );
    let pixels: Vec<_> = (0..48).map(|j| (j as f32 * 0.3).cos()).collect();
    let pos = &weights["embeddings.position_embeddings"].values;
    let patches: Vec<_> = (0..4)
        .map(|i| {
            (0..12)
                .map(|k| {
                    let (c, dy, dx) = (k / 4, k / 2 % 2, k % 2);
                    pixels[c * 16 + (i / 2 * 2 + dy) * 4 + i % 2 * 2 + dx]
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let kernel = &weights[&format!("{STEM}.weight")].values;
    let expected: Vec<_> = (0..5)
        .flat_map(|r| {
            let patches = &patches;
            (0..2).map(move |h| {
                let v = if r == 0 {
                    [0.3, -0.7][h]
                } else {
                    kernel[h * 12..][..12]
                        .iter()
                        .zip(&patches[r - 1])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        + [0.15, -0.2][h]
                };
                v + pos[r * 2 + h] + [0.2 * 0.5 + 0.6 * -0.5, -0.6 * 0.25 + 0.8 * 0.8][h]
            })
        })
        .collect();
    let x = Tensor::from_f32(&[1, 3, 4, 4], &pixels).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph(m.graph, m.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let y = session.run(&[("pixel_values", &x)]).unwrap();
    assert_eq!(session.outputs()[0].name, "hidden_states");
    assert_eq!(y[0].shape, [1, 5, 2]);
    for (a, b) in y[0].to_vec_f32().iter().zip(&expected) {
        assert!((a - b).abs() < 3e-5, "got {a}, expected {b}");
    }
}
