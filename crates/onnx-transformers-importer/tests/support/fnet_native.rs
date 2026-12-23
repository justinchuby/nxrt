use super::{
    Admission, EPSILON, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, SourceTensor, VOCAB, Weights, add,
    linear, norm, tanh_gelu, weights, write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_bert_pretraining_checkpoint, import_encoder_checkpoint,
};
use serde_json::{Value, json};
use std::sync::Arc;

const WORDS: &str = "embeddings.word_embeddings.weight";

fn put(w: &mut Weights, name: String, dims: &[usize], seed: usize) {
    let values = (0..dims.iter().product())
        .map(|i| ((i * 13 + seed * 5) % 29) as f32 * 0.079 - 0.91)
        .collect();
    w.insert(
        name,
        SourceTensor {
            shape: dims.to_vec(),
            values,
        },
    );
}

fn fixture() -> Weights {
    let mut w = weights();
    for i in 0..LAYERS {
        for suffix in ["weight", "bias"] {
            let original = w
                .remove(&format!(
                    "encoder.layer.{i}.attention.output.LayerNorm.{suffix}"
                ))
                .unwrap();
            w.insert(
                format!("encoder.layer.{i}.fourier.output.LayerNorm.{suffix}"),
                original,
            );
        }
    }
    w.retain(|name, _| !name.contains(".attention."));
    for (stem, out, seed) in [
        ("embeddings.projection", HIDDEN, 3),
        ("cls.predictions.transform.dense", HIDDEN, 7),
        ("pooler.dense", HIDDEN, 11),
        ("cls.seq_relationship", 2, 15),
    ] {
        put(&mut w, format!("{stem}.weight"), &[out, HIDDEN], seed);
        put(&mut w, format!("{stem}.bias"), &[out], seed + 1);
    }
    put(
        &mut w,
        "cls.predictions.transform.LayerNorm.weight".into(),
        &[HIDDEN],
        13,
    );
    put(
        &mut w,
        "cls.predictions.transform.LayerNorm.bias".into(),
        &[HIDDEN],
        14,
    );
    put(&mut w, "cls.predictions.bias".into(), &[VOCAB], 17);
    w
}

fn config(class: &str) -> Value {
    json!({
        "model_type":"fnet", "architectures":[class], "torch_dtype":"float32",
        "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE, "num_hidden_layers":LAYERS,
        "vocab_size":VOCAB, "max_position_embeddings":POSITIONS, "type_vocab_size":2,
        "hidden_act":"gelu_new", "layer_norm_eps":EPSILON, "pad_token_id":3,
        "use_fft":true, "use_tpu_fourier_optimizations":false, "tpu_short_seq_length":POSITIONS,
    })
}

fn key(name: &str) -> String {
    if name.starts_with("cls.") {
        name.to_owned()
    } else {
        format!("fnet.{name}")
    }
}

fn real_dft(x: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let seq = x.len();
    (0..seq)
        .map(|p| {
            (0..HIDDEN)
                .map(|k| {
                    x.iter()
                        .enumerate()
                        .map(|(i, row)| {
                            row.iter()
                                .enumerate()
                                .map(|(j, &v)| {
                                    let phase = std::f64::consts::TAU
                                        * ((p * i) as f64 / seq as f64
                                            + (k * j) as f64 / HIDDEN as f64);
                                    f64::from(v) * phase.cos()
                                })
                                .sum::<f64>()
                        })
                        .sum::<f64>() as f32
                })
                .collect()
        })
        .collect()
}

fn reference(w: &Weights, ids: &[i64], types: &[i64]) -> Vec<Vec<f32>> {
    let row = |table: &str, index: usize| &w[table].values[index * HIDDEN..(index + 1) * HIDDEN];
    let mut x: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let summed = add(
                &add(
                    row(WORDS, id as usize),
                    row("embeddings.token_type_embeddings.weight", types[i] as usize),
                ),
                row("embeddings.position_embeddings.weight", i),
            );
            linear(
                w,
                "embeddings.projection",
                &norm(w, "embeddings.LayerNorm", &summed, EPSILON),
            )
        })
        .collect();
    for layer in 0..LAYERS {
        let stem = |role| format!("encoder.layer.{layer}.{role}");
        let mixed = real_dft(&x);
        for (row, transformed) in x.iter_mut().zip(mixed) {
            let mixed = norm(
                w,
                &stem("fourier.output.LayerNorm"),
                &add(row, &transformed),
                EPSILON,
            );
            let up: Vec<_> = linear(w, &stem("intermediate.dense"), &mixed)
                .into_iter()
                .map(tanh_gelu)
                .collect();
            let down = linear(w, &stem("output.dense"), &up);
            *row = norm(w, &stem("output.LayerNorm"), &add(&mixed, &down), EPSILON);
        }
    }
    x
}

#[test]
fn fnet_preserves_complex_mixing_until_both_axes_and_keeps_unmasked_token_geometry() {
    let w = fixture();
    let root = tempfile::tempdir().unwrap();
    write_mapped_checkpoint(
        root.path(),
        &w,
        &config("FNetForPreTraining"),
        |name| Some(key(name)),
        &[],
    );
    let pretraining = import_bert_pretraining_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let features =
        import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let graph = &pretraining.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(
        graph
            .nodes()
            .values()
            .all(|n| n.is_default_domain() && n.op_type != "Attention")
    );
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "DFT")
            .count(),
        2 * LAYERS
    );
    for (role, data) in &w {
        let name = key(role);
        let weight = pretraining.weights.named_initializer(&name).unwrap();
        assert_eq!(weight.weight().dims(), data.shape);
        assert_eq!(
            pretraining.weights.bytes(weight.weight()).unwrap(),
            data.values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert!(
            pretraining
                .weights
                .external_mmap_provenance(weight.weight())
                .is_some()
        );
        if role.starts_with("cls.") || role.starts_with("pooler.") {
            assert!(features.weights.named_initializer(&name).is_none());
        }
    }

    for opt in ["none", "all"] {
        let make_session = |model: &onnx_transformers_importer::ImportedEncoderCheckpoint| {
            InferenceSession::builder()
                .model_graph(model.model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap()
        };
        let mut task = make_session(&pretraining);
        let mut encoder = make_session(&features);
        assert!(
            task.inputs()
                .iter()
                .map(|p| p.name.as_str())
                .eq(["input_ids", "token_type_ids"])
        );
        assert!(
            task.outputs()
                .iter()
                .map(|p| p.name.as_str())
                .eq(["prediction_logits", "seq_relationship_logits"])
        );
        for (ids, types) in [
            (&[2, 3, 4][..], &[0, 1, 0][..]),
            (&[1, 3, 4, 2, 0][..], &[1, 0, 1, 0, 1][..]),
        ] {
            let hidden = reference(&w, ids, types);
            let padded_extent = reference(&w, &ids[..ids.len() - 1], &types[..types.len() - 1]);
            assert!(
                hidden[0]
                    .iter()
                    .zip(&padded_extent[0])
                    .any(|(a, b)| (a - b).abs() > 0.01)
            );
            let prediction: Vec<_> = hidden
                .iter()
                .flat_map(|row| {
                    let x: Vec<_> = linear(&w, "cls.predictions.transform.dense", row)
                        .into_iter()
                        .map(tanh_gelu)
                        .collect();
                    let x = norm(&w, "cls.predictions.transform.LayerNorm", &x, EPSILON);
                    w[WORDS]
                        .values
                        .chunks_exact(HIDDEN)
                        .zip(&w["cls.predictions.bias"].values)
                        .map(|(weights, bias)| {
                            weights.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() + bias
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            let pooled: Vec<_> = linear(&w, "pooler.dense", &hidden[0])
                .into_iter()
                .map(f32::tanh)
                .collect();
            let sentence = linear(&w, "cls.seq_relationship", &pooled);
            let features: Vec<_> = hidden.into_iter().flatten().collect();
            let shape = [1, ids.len()];
            let input_ids = Tensor::from_i64(&shape, ids).unwrap();
            let segments = Tensor::from_i64(&shape, types).unwrap();
            let inputs = [("input_ids", &input_ids), ("token_type_ids", &segments)];
            let result = task.run(&inputs).unwrap();
            let feature_result = encoder.run(&inputs).unwrap();
            assert_eq!(result.len(), 2);
            assert_eq!(feature_result.len(), 1);
            for (output, expected, dimensions) in [
                (&result[0], &prediction, &[1, ids.len(), VOCAB][..]),
                (&result[1], &sentence, &[1, 2][..]),
                (&feature_result[0], &features, &[1, ids.len(), HIDDEN][..]),
            ] {
                assert_eq!(output.shape, dimensions);
                let values = output.to_vec_f32();
                assert_eq!(values.len(), expected.len());
                for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{opt} seq={} value[{i}]: Native={a} scalar={b}",
                        ids.len()
                    );
                }
            }
        }
    }
}

#[test]
fn fnet_rejects_tpu_fourier_profile_before_mapping_weights() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config("FNetModel");
    cfg["use_tpu_fourier_optimizations"] = json!(true);
    std::fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let error =
        import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("TPU-specific Fourier is not the standard FFT path");
    assert!(format!("{error:#}").contains("TPU-specific Fourier matrices"));
}
