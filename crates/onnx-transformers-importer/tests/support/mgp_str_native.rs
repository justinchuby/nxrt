use super::{Admission, SourceTensor, Weights, linear, norm, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_mgp_str_checkpoint};
use serde_json::json;
use std::sync::Arc;

const WIDTH: usize = 8;
const EPS: f32 = 1e-5;
const HEADS: [(&str, usize); 3] = [("char", 4), ("bpe", 5), ("wp", 6)];

fn fixture() -> Weights {
    let mut weights = Weights::new();
    let mut insert = |key: &str, shape: &[usize], values: Vec<f32>| {
        weights.insert(
            key.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    let seed = |n: usize, k: usize| {
        (0..n)
            .map(|i| ((i * 13 + k * 7) % 31) as f32 * 0.051 - 0.72)
            .collect()
    };
    insert(
        "mgp_str.embeddings.cls_token",
        &[1, 1, WIDTH],
        seed(WIDTH, 1),
    );
    insert(
        "mgp_str.embeddings.pos_embed",
        &[1, 3, WIDTH],
        seed(3 * WIDTH, 2),
    );
    insert(
        "mgp_str.embeddings.proj.weight",
        &[WIDTH, 1, 1, 1],
        seed(WIDTH, 3),
    );
    insert("mgp_str.embeddings.proj.bias", &[WIDTH], seed(WIDTH, 4));
    let block = "mgp_str.encoder.blocks.0";
    for (name, output) in [
        ("attn.qkv", WIDTH * 3),
        ("attn.proj", WIDTH),
        ("mlp.fc1", WIDTH),
        ("mlp.fc2", WIDTH),
    ] {
        insert(
            &format!("{block}.{name}.weight"),
            &[output, WIDTH],
            vec![0.; output * WIDTH],
        );
        insert(&format!("{block}.{name}.bias"), &[output], vec![0.; output]);
    }
    let mut norms = vec![format!("{block}.norm1"), format!("{block}.norm2")];
    for (i, (name, labels)) in HEADS.into_iter().enumerate() {
        let a3 = format!("{name}_a3_module");
        norms.extend([format!("{a3}.token_norm"), format!("{a3}.norm")]);
        insert(
            &format!("{a3}.tokenLearner.0.weight"),
            &[WIDTH, 1, 1, 1],
            seed(WIDTH, 6 + i),
        );
        insert(
            &format!("{a3}.tokenLearner.1.weight"),
            &[2, WIDTH, 1, 1],
            seed(2 * WIDTH, 9 + i),
        );
        insert(
            &format!("{a3}.feat.weight"),
            &[WIDTH, 1, 1, 1],
            seed(WIDTH, 12 + i),
        );
        insert(
            &format!("{name}_head.weight"),
            &[labels, WIDTH],
            seed(labels * WIDTH, 15 + i),
        );
        insert(
            &format!("{name}_head.bias"),
            &[labels],
            seed(labels, 18 + i),
        );
    }
    for stem in norms {
        insert(&format!("{stem}.weight"), &[WIDTH], vec![1.; WIDTH]);
        insert(&format!("{stem}.bias"), &[WIDTH], vec![0.; WIDTH]);
    }
    weights
}

fn expected(w: &Weights, name: &str, pixels: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let rows = std::iter::once(w["mgp_str.embeddings.cls_token"].values.clone()).chain(
        pixels
            .iter()
            .map(|&x| linear(w, "mgp_str.embeddings.proj", &[x])),
    );
    let a3 = format!("{name}_a3_module");
    let rows: Vec<_> = rows
        .zip(w["mgp_str.embeddings.pos_embed"].values.chunks_exact(WIDTH))
        .map(|(mut row, pos)| {
            for (x, p) in row.iter_mut().zip(pos) {
                *x += p;
            }
            norm(w, &format!("{a3}.token_norm"), &row, EPS)
        })
        .collect();
    let groups = &w[&format!("{a3}.tokenLearner.0.weight")].values;
    let feat = &w[&format!("{a3}.feat.weight")].values;
    let mut maps = Vec::new();
    let mut logits = Vec::new();
    for selector in w[&format!("{a3}.tokenLearner.1.weight")]
        .values
        .chunks_exact(WIDTH)
    {
        let mut scores: Vec<_> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .zip(groups)
                    .zip(selector)
                    .map(|((&x, &g), &s)| (x * g) * s)
                    .sum::<f32>()
                    .exp()
            })
            .collect();
        let sum: f32 = scores.iter().sum();
        scores.iter_mut().for_each(|x| *x /= sum);
        let pooled: Vec<_> = (0..WIDTH)
            .map(|i| {
                rows.iter()
                    .zip(&scores)
                    .map(|(row, p)| (row[i] * feat[i]) * p)
                    .sum()
            })
            .collect();
        let pooled = norm(w, &format!("{a3}.norm"), &pooled, EPS);
        logits.extend(linear(w, &format!("{name}_head"), &pooled));
        maps.extend(scores);
    }
    (logits, maps)
}

#[test]
fn mgp_str_preserves_three_distinct_head_outputs_and_a3_maps() {
    let weights = fixture();
    let pixels = [0.27, -0.46];
    for extra in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let config = json!({
            "model_type": "mgp-str", "architectures": ["MGPSTRModel"], "torch_dtype": "float32",
            "image_size": [1, 2], "patch_size": 1, "num_channels": 1, "hidden_size": WIDTH,
            "num_attention_heads": 2, "num_hidden_layers": 1, "mlp_ratio": 1,
            "max_token_length": 2, "num_character_labels": 4, "num_bpe_labels": 5, "num_wordpiece_labels": 6,
            "output_a3_attentions": extra, "output_hidden_states": null,
        });
        write_mapped_checkpoint(root.path(), &weights, &config, |k| Some(k.into()), &[]);
        let imported =
            import_mgp_str_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.pixel_dimensions, (2, 1));
        assert_eq!(imported.max_token_length, 2);
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        let entry = imported
            .weights
            .named_initializer("char_a3_module.feat.weight")
            .unwrap();
        assert!(
            imported
                .weights
                .external_mmap_provenance(entry.weight())
                .is_some()
        );
        let inputs = Tensor::from_f32(&[1, 1, 1, 2], &pixels).unwrap();
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let outputs = session.run(&[("pixel_values", &inputs)]).unwrap();
            assert_eq!(outputs.len(), if extra { 6 } else { 3 });
            let close = |output: &Tensor, expected: &[f32]| {
                for (a, b) in output.to_vec_f32().iter().zip(expected) {
                    assert!((a - b).abs() < 5e-5, "{optimization}: {a} != {b}");
                }
            };
            for (i, (name, labels)) in HEADS.into_iter().enumerate() {
                let (logits, attention) = expected(&weights, name, &pixels);
                assert_eq!(outputs[i].shape, [1, 2, labels]);
                close(&outputs[i], &logits);
                if extra {
                    assert_eq!(outputs[i + 3].shape, [1, 2, 3]);
                    close(&outputs[i + 3], &attention);
                }
            }
        }
    }
}
