use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_glm_image_vq_encoder_checkpoint};
use serde_json::{Value, json};
use std::sync::Arc;

const TABLE: [[f32; 3]; 5] = [
    [0., 0., 0.],
    [4., 0., 0.],
    [4., 0., 0.],
    [0., 5., 0.],
    [0., 0., -7.],
];
const WEIGHT: [f32; 6] = [2., 0., 0., -3., 1., 1.];
const BIAS: [f32; 3] = [-2., 3., -2.];
const BETA: f32 = 0.4;

fn fixture() -> (Weights, Value) {
    let weights = [
        ("quant_conv.weight", &[3, 2, 1, 1][..], WEIGHT.to_vec()),
        ("quant_conv.bias", &[3], BIAS.to_vec()),
        ("quantize.embedding.weight", &[5, 3], TABLE.concat()),
        ("post_quant_conv.weight", &[2, 3, 1, 1], vec![1.; 6]),
        ("post_quant_conv.bias", &[2], vec![1.; 2]),
    ]
    .map(|(name, shape, values)| {
        (
            name.to_owned(),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        )
    })
    .into_iter()
    .collect();
    let config = json!({
        "architectures":["GlmImageVQVAE"], "model_type":"glm_image_vqmodel", "dtype":"float32",
        "latent_channels":2, "embed_dim":3, "num_embeddings":5, "beta":BETA,
    });
    (weights, config)
}

fn unit(x: [f32; 3]) -> [f32; 3] {
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    x.map(|v| v / norm)
}

fn reference(input: &[f32], batch: usize, area: usize) -> (Vec<i64>, Vec<f32>, f32) {
    let mut features = vec![0.; batch * 3 * area];
    let mut codes = Vec::new();
    let mut loss = 0.;
    for (b, frame) in input.chunks_exact(2 * area).enumerate() {
        for i in 0..area {
            let (x, y) = (frame[i], frame[area + i]);
            let projected = unit([2. * x - 2., -3. * y + 3., x + y - 2.]);
            let mut best = (0, f32::INFINITY, [0.; 3]);
            for (id, candidate) in TABLE.into_iter().map(unit).enumerate() {
                let d = candidate
                    .iter()
                    .zip(projected)
                    .map(|(&a, p)| (a - p).powi(2))
                    .sum();
                if d < best.1 {
                    best = (id, d, candidate);
                }
            }
            codes.push(best.0 as i64);
            for (c, v) in best.2.into_iter().enumerate() {
                features[(b * 3 + c) * area + i] = v;
            }
            loss += best.1;
        }
    }
    (
        codes,
        features,
        (1. + BETA) * loss / (batch * 3 * area) as f32,
    )
}

#[test]
fn glm_image_vq_matches_normalized_codes_and_loss_for_symbolic_latents() {
    let dir = tempfile::tempdir().unwrap();
    let (weights, config) = fixture();
    write_mapped_checkpoint(dir.path(), &weights, &config, |name| Some(name.into()), &[]);
    let imported = import_glm_image_vq_encoder_checkpoint(
        dir.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(imported.latent_channels, 2);
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .values()
            .all(|n| n.is_default_domain())
    );
    assert!(
        imported
            .weights
            .named_initializer("post_quant_conv.weight")
            .is_none()
    );
    let bound = imported
        .weights
        .named_initializer("quantize.embedding.weight")
        .unwrap();
    let (_, _, size) = imported
        .weights
        .external_mmap_provenance(bound.weight())
        .unwrap();
    assert_eq!(size, 60);
    for opt in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(imported.graph.clone(), imported.weights.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", opt)
            .build()
            .unwrap();
        let names: Vec<_> = session.outputs().iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "last_hidden_state",
                "quantized_last_hidden_state",
                "image_tokens",
                "embedding_loss"
            ]
        );
        for (batch, h, w, values) in [
            (
                2,
                1,
                3,
                &[1., 3., 1., 1., 1., -3., 0.5, 5., -4., 3., 1., 1.][..],
            ),
            (1, 2, 2, &[1., 3., 0., 1., 1., 1., 1., -3.][..]),
        ] {
            let x = Tensor::from_f32(&[batch, 2, h, w], values).unwrap();
            let y = session.run(&[("hidden_states", &x)]).unwrap();
            let (codes, features, loss) = reference(values, batch, h * w);
            assert_eq!(
                codes[..2],
                [0, 1],
                "the fixture must exercise a zero row and a first-index tie"
            );
            assert_eq!(y[0].shape, [batch, 2, h, w]);
            assert_eq!(y[0].to_vec_f32(), values);
            assert_eq!(y[1].shape, [batch, 3, h, w]);
            for (a, b) in y[1].to_vec_f32().into_iter().zip(features) {
                assert!((a - b).abs() < 1e-6, "{opt}: {a} != {b}");
            }
            assert_eq!(y[2].shape, [batch * h * w]);
            assert_eq!(y[2].to_vec_i64(), codes);
            assert!(y[3].shape.is_empty());
            assert!((y[3].to_vec_f32()[0] - loss).abs() < 1e-6);
        }
    }
}

#[test]
fn glm_image_vq_rejects_narrow_weights_and_wrong_codebook_geometry() {
    let (mut weights, mut config) = fixture();
    let dir = tempfile::tempdir().unwrap();
    config["dtype"] = json!("bfloat16");
    write_mapped_checkpoint(dir.path(), &weights, &config, |name| Some(name.into()), &[]);
    let import = || {
        import_glm_image_vq_encoder_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let Err(err) = import() else {
        panic!("narrow dtype unexpectedly admitted")
    };
    assert!(
        err.to_string()
            .contains("explicitly declared original Float32"),
        "{err:#}"
    );
    config["dtype"] = json!("float32");
    weights.get_mut("quantize.embedding.weight").unwrap().shape = vec![3, 5];
    write_mapped_checkpoint(dir.path(), &weights, &config, |name| Some(name.into()), &[]);
    let Err(err) = import() else {
        panic!("transposed codebook unexpectedly admitted")
    };
    assert!(
        format!("{err:#}").contains("quantize.embedding.weight"),
        "{err:#}"
    );
}
