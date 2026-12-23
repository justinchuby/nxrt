use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_image_classification_checkpoint,
    import_image_feature_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

const EPSILON: f32 = 1e-5;
const GLOBAL: &str = "encoder.network.0.blocks.1";

fn tensor(weights: &mut Weights, key: &str, shape: &[usize], values: Vec<f32>) {
    assert_eq!(shape.iter().product::<usize>(), values.len());
    weights.insert(
        key.into(),
        SourceTensor {
            shape: shape.to_vec(),
            values,
        },
    );
}

fn affine(weights: &mut Weights, key: &str, shape: &[usize], values: Vec<f32>, bias: Vec<f32>) {
    tensor(weights, &format!("{key}.weight"), shape, values);
    tensor(weights, &format!("{key}.bias"), &shape[..1], bias);
}

fn bn(weights: &mut Weights, key: &str, channels: usize) {
    for (name, value) in [
        ("weight", 1.),
        ("bias", 0.),
        ("running_mean", 0.),
        ("running_var", 1. - EPSILON),
    ] {
        tensor(
            weights,
            &format!("{key}.{name}"),
            &[channels],
            vec![value; channels],
        );
    }
}

fn fixture() -> Weights {
    let mut weights = Weights::new();
    let patch = "patch_embed.patch_embedding";
    let mut first = vec![0.; 9];
    first[4] = 1.;
    affine(
        &mut weights,
        &format!("{patch}.0"),
        &[1, 1, 3, 3],
        first,
        vec![0.],
    );
    bn(&mut weights, &format!("{patch}.1"), 1);
    let mut second = vec![0.; 18];
    second[4] = 1.;
    second[13] = 2.;
    affine(
        &mut weights,
        &format!("{patch}.3"),
        &[2, 1, 3, 3],
        second,
        vec![0., 1.],
    );
    bn(&mut weights, &format!("{patch}.4"), 2);

    for key in [
        "encoder.network.0.blocks.0".to_owned(),
        format!("{GLOBAL}.local_representation"),
    ] {
        affine(
            &mut weights,
            &format!("{key}.depth_wise_conv"),
            &[2, 1, 3, 3],
            vec![0.; 18],
            vec![0.; 2],
        );
        bn(&mut weights, &format!("{key}.norm"), 2);
        for role in ["point_wise_conv1", "point_wise_conv2"] {
            affine(
                &mut weights,
                &format!("{key}.{role}"),
                &[2, 2, 1, 1],
                vec![0.; 4],
                vec![0.; 2],
            );
        }
        tensor(
            &mut weights,
            &format!("{key}.layer_scale"),
            &[2, 1, 1],
            vec![1.; 2],
        );
    }
    for role in ["to_query", "to_key", "proj", "final"] {
        affine(
            &mut weights,
            &format!("{GLOBAL}.attn.{role}"),
            &[2, 2],
            vec![1., 0., 0., 1.],
            vec![0.; 2],
        );
    }
    tensor(
        &mut weights,
        &format!("{GLOBAL}.attn.w_g"),
        &[2, 1],
        vec![3., -4.],
    );
    tensor(
        &mut weights,
        &format!("{GLOBAL}.layer_scale_1"),
        &[2, 1, 1],
        vec![0.4, 0.7],
    );
    tensor(
        &mut weights,
        &format!("{GLOBAL}.layer_scale_2"),
        &[2, 1, 1],
        vec![0.2, 0.3],
    );
    bn(&mut weights, &format!("{GLOBAL}.linear.norm1"), 2);
    for role in ["fc1", "fc2"] {
        affine(
            &mut weights,
            &format!("{GLOBAL}.linear.{role}"),
            &[2, 2, 1, 1],
            vec![0.; 4],
            vec![0.; 2],
        );
    }
    bn(&mut weights, "norm", 2);
    affine(
        &mut weights,
        "head",
        &[2, 2],
        vec![1., 0., 0., 2.],
        vec![0.1, 0.2],
    );
    affine(
        &mut weights,
        "dist_head",
        &[2, 2],
        vec![0., 3., 4., 0.],
        vec![-0.3, 0.4],
    );
    weights
}

#[test]
fn swiftformer_returns_original_features_and_averages_distillation_logits() {
    let w = fixture();
    for classify in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let config = json!({
            "model_type":"swiftformer", "dtype":"float32",
            "architectures":[if classify { "SwiftFormerForImageClassification" } else { "SwiftFormerModel" }],
            "depths":[2], "embed_dims":[2], "downsamples":[], "num_channels":1, "mlp_ratio":1,
            "num_labels":2, "batch_norm_eps":EPSILON, "use_layer_scale":true,
        });
        write_mapped_checkpoint(
            dir.path(),
            &w,
            &config,
            |key| {
                if key.starts_with("encoder.") || key.starts_with("patch_embed.") {
                    Some(if classify {
                        format!("swiftformer.{key}")
                    } else {
                        key.into()
                    })
                } else {
                    classify.then(|| key.into())
                }
            },
            &[],
        );
        let admission = Arc::new(Admission);
        let (graph, weights) = if classify {
            let m = import_image_classification_checkpoint(
                dir.path(),
                admission,
                ImportOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
            assert_eq!(m.num_labels, 2);
            assert!(m.pixel_dimensions.is_none());
            (m.graph, m.weights)
        } else {
            let m =
                import_image_feature_checkpoint(dir.path(), admission, ImportOptions::default())
                    .unwrap_or_else(|e| panic!("{e:#}"));
            assert_eq!(m.layout, ImageFeatureLayout::Nchw { channels: 2 });
            (m.graph, m.weights)
        };
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|node| node.is_default_domain()));
        let key = format!(
            "{}{GLOBAL}.attn.w_g",
            if classify { "swiftformer." } else { "" }
        );
        let weight = weights.named_initializer(&key).unwrap();
        assert!(weights.external_mmap_provenance(weight.weight()).is_some());
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            for (h, width) in [(5, 9), (4, 5)] {
                let values: Vec<_> = (0..h * width)
                    .map(|i| 0.2 + ((i * 13) % 17) as f32 * 0.1)
                    .collect();
                let x: Vec<_> = (0..h)
                    .step_by(4)
                    .flat_map(|y| (0..width).step_by(4).map(move |x| y * width + x))
                    .map(|i| [values[i], 2. * values[i] + 1.])
                    .collect();
                let q: Vec<_> = x
                    .iter()
                    .map(|&[a, b]| {
                        let n = (a * a + b * b).sqrt();
                        [a / n, b / n]
                    })
                    .collect();
                let sum: [f32; 2] = std::array::from_fn(|c| q.iter().map(|row| row[c]).sum());
                let rows: Vec<_> = x
                    .iter()
                    .zip(q)
                    .map(|(x, q)| {
                        [
                            x[0] + 0.4 * (sum[0] * q[0] + q[0]),
                            x[1] + 0.7 * (sum[1] * q[1] + q[1]),
                        ]
                    })
                    .collect();
                let input = Tensor::from_f32(&[1, 1, h, width], &values).unwrap();
                let out = session.run(&[("pixel_values", &input)]).unwrap();
                assert_eq!(out.len(), 1);
                let expected = if classify {
                    let [a, b]: [f32; 2] = std::array::from_fn(|c| {
                        rows.iter().map(|row| row[c]).sum::<f32>() / rows.len() as f32
                    });
                    assert_eq!(out[0].shape, [1, 2]);
                    vec![(a + 3. * b - 0.2) / 2., (2. * b + 4. * a + 0.6) / 2.]
                } else {
                    assert_eq!(out[0].shape, [1, 2, h.div_ceil(4), width.div_ceil(4)]);
                    (0..2)
                        .flat_map(|c| rows.iter().map(move |row| row[c]))
                        .collect()
                };
                let actual = out[0].to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.into_iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 5e-5,
                        "{opt} classifier={classify} {h}x{width}: {a} != {b}"
                    );
                }
            }
        }
    }
}
