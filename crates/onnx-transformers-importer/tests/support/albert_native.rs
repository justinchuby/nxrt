use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, POSITIONS, SourceTensor, VOCAB, Weights, add,
    linear, norm, reference_blocks, tanh_gelu, weights, write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_masked_lm_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

const EMBED: usize = 3;
const PROJECTION: &str = "encoder.embedding_hidden_mapping_in";

fn albert_weights() -> Weights {
    let mut w = weights();
    for (name, tensor) in &mut w {
        if name.starts_with("embeddings.") {
            *tensor.shape.last_mut().unwrap() = EMBED;
            tensor.values = tensor
                .values
                .chunks_exact(HIDDEN)
                .flat_map(|row| row[..EMBED].iter().copied())
                .collect();
        }
    }
    for (name, shape, seed) in [
        (
            "encoder.embedding_hidden_mapping_in.weight",
            &[HIDDEN, EMBED][..],
            1,
        ),
        ("encoder.embedding_hidden_mapping_in.bias", &[HIDDEN][..], 2),
        ("predictions.dense.weight", &[EMBED, HIDDEN][..], 3),
        ("predictions.dense.bias", &[EMBED][..], 4),
        ("predictions.LayerNorm.weight", &[EMBED][..], 5),
        ("predictions.LayerNorm.bias", &[EMBED][..], 6),
        ("predictions.bias", &[VOCAB][..], 7),
    ] {
        let values = (0..shape.iter().product())
            .map(|index| ((index * 7 + seed * 3) % 17) as f32 * 0.06 - 0.4)
            .collect();
        w.insert(
            name.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    }
    w
}

fn source_name(name: &str, inner: usize) -> String {
    if name.starts_with("predictions.") {
        return name.into();
    }
    let Some((index, role)) = name
        .strip_prefix("encoder.layer.")
        .and_then(|s| s.split_once('.'))
    else {
        return format!("albert.{name}");
    };
    let index = index.parse::<usize>().unwrap();
    let role = role
        .replace("attention.self.", "attention.")
        .replace("attention.output.", "attention.")
        .replace("intermediate.dense.", "ffn.")
        .replace("output.dense.", "ffn_output.")
        .replace("output.LayerNorm.", "full_layer_layer_norm.");
    format!(
        "albert.encoder.albert_layer_groups.{}.albert_layers.{}.{role}",
        index / inner,
        index % inner
    )
}

#[test]
fn albert_projects_narrow_embeddings_and_reuses_layers_in_group_order() {
    let weights = albert_weights();
    let ids = [2, 1, 4, 3];
    let types = [1, 0, 0, 1];
    let keep = [1, 0, 1, 1];
    let row = |name: &str, i| &weights[name].values[i * EMBED..(i + 1) * EMBED];
    let initial: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let x = add(
                &add(
                    row("embeddings.word_embeddings.weight", id as usize),
                    row("embeddings.token_type_embeddings.weight", types[i] as usize),
                ),
                row("embeddings.position_embeddings.weight", i),
            );
            linear(
                &weights,
                PROJECTION,
                &norm(&weights, "embeddings.LayerNorm", &x, EPSILON),
            )
        })
        .collect();
    for (groups, inner, depth, order) in [(2, 1, 4, [0, 0, 1, 1]), (1, 2, 2, [0, 1, 0, 1])] {
        let root = tempfile::tempdir().unwrap();
        let cfg = json!({
            "model_type": "albert", "architectures": ["AlbertForMaskedLM"],
            "embedding_size": EMBED, "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": depth, "num_hidden_groups": groups, "inner_group_num": inner,
            "num_attention_heads": HEADS, "vocab_size": VOCAB, "max_position_embeddings": POSITIONS,
            "type_vocab_size": 2, "hidden_act": "gelu_new", "layer_norm_eps": EPSILON,
            "dtype": "float32", "down_scale_factor": 1, "num_memory_blocks": 0,
        });
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &cfg,
            |name| Some(source_name(name, inner)),
            &[(
                "predictions.decoder.bias",
                &[VOCAB],
                &weights["predictions.bias"].values,
            )],
        );
        let hidden = reference_blocks(&weights, initial.clone(), &keep, EPSILON, tanh_gelu, order);
        let logits_bias = &weights["predictions.bias"].values;
        let logits: Vec<_> = hidden
            .iter()
            .flat_map(|x| {
                let transformed: Vec<_> = linear(&weights, "predictions.dense", x)
                    .into_iter()
                    .map(tanh_gelu)
                    .collect();
                let normed = norm(&weights, "predictions.LayerNorm", &transformed, EPSILON);
                (0..VOCAB).map(move |token| {
                    row("embeddings.word_embeddings.weight", token)
                        .iter()
                        .zip(&normed)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        + logits_bias[token]
                })
            })
            .collect();
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        let mlm =
            import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        for (imported, expected, output_width, output_name) in [
            (
                features,
                hidden.into_iter().flatten().collect(),
                HIDDEN,
                "hidden_states",
            ),
            (mlm, logits, VOCAB, "logits"),
        ] {
            assert_eq!(imported.model.graph.opset_import(""), Some(29));
            assert!(
                imported
                    .model
                    .graph
                    .nodes()
                    .values()
                    .all(|n| n.is_default_domain())
            );
            assert_eq!(imported.model.output_name, output_name);
            assert!(
                imported
                    .weights
                    .named_initializer("predictions.decoder.bias")
                    .is_none()
            );
            assert!(
                imported
                    .weights
                    .named_initializer("predictions.decoder.weight")
                    .is_none()
            );
            for (name, tensor) in &weights {
                let key = source_name(name, inner);
                if key.starts_with("predictions.") && output_name == "hidden_states" {
                    assert!(imported.weights.named_initializer(&key).is_none());
                    continue;
                }
                let weight = imported
                    .weights
                    .named_initializer(&key)
                    .unwrap_or_else(|| panic!("missing {key}"));
                assert_eq!(weight.weight().dims(), tensor.shape);
                assert_eq!(
                    imported.weights.bytes(weight.weight()).unwrap(),
                    tensor
                        .values
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>()
                );
                assert!(
                    imported
                        .weights
                        .external_mmap_provenance(weight.weight())
                        .is_some()
                );
            }
            for optimization in ["none", "all"] {
                let mut session = InferenceSession::builder()
                    .model_graph(imported.model.graph.clone(), imported.weights.clone())
                    .device(DevicePreference::Cpu)
                    .option("optimization", optimization)
                    .build()
                    .unwrap();
                let shape = [1, ids.len()];
                let input_ids = Tensor::from_i64(&shape, &ids).unwrap();
                let attention_mask = Tensor::from_i64(&shape, &keep).unwrap();
                let token_type_ids = Tensor::from_i64(&shape, &types).unwrap();
                let outputs = session
                    .run(&[
                        ("input_ids", &input_ids),
                        ("attention_mask", &attention_mask),
                        ("token_type_ids", &token_type_ids),
                    ])
                    .unwrap();
                let [output] = outputs.as_slice() else {
                    panic!("expected a single ALBERT output")
                };
                assert_eq!(output.shape, [1, ids.len(), output_width]);
                let actual = output.to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 4e-4,
                        "{output_name}[{i}]: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}
